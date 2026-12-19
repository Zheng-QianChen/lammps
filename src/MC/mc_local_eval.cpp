/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "mc_local_eval.h"

#include "atom.h"
#include "atom_vec.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "input.h"
#include "label_map.h"
#include "lammps.h"
#include "modify.h"
#include "neighbor.h"
#include "pair.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

MCLocalEval::MCLocalEval(LAMMPS *lmp, const std::string &pair_file_in) :
    Pointers(lmp), sub_lmp(nullptr), pair_file(pair_file_in), r_patch(0.0), host_q_flag(0)
{
}

MCLocalEval::~MCLocalEval()
{
  delete sub_lmp;
}

void MCLocalEval::init()
{
  // Minimal single-rank, fixed 3D orthogonal box, short-range pair-only PoC scope checks
  if (comm->nprocs != 1) error->all(FLERR, "MCLocalEval PoC requires 1 MPI rank");
  if ((domain->dimension != 3) || domain->triclinic || domain->box_change)
    error->all(FLERR, "MCLocalEval PoC requires a fixed 3D orthogonal box");
  if (atom->molecular != Atom::ATOMIC)
    error->all(FLERR, "MCLocalEval PoC requires atomic (non-molecular) systems");
  if (!force->pair || force->kspace || force->bond || force->angle || force->dihedral ||
      force->improper)
    error->all(FLERR, "MCLocalEval PoC supports short-range pair potentials only (no kspace/bonded)");
  if (force->pair->tail_flag)
    error->all(FLERR, "MCLocalEval PoC does not support pair_modify tail yes");
  if ((neighbor->nex_type != 0) || (neighbor->nex_group != 0) || (neighbor->nex_mol != 0) ||
      neighbor->includegroup)
    error->all(FLERR, "MCLocalEval PoC does not support neigh_modify exclude/include");
  for (auto *ifix : modify->get_fix_list())
    if (ifix->thermo_energy)
      error->all(FLERR, "MCLocalEval PoC does not support fixes that add potential energy");
  if (pair_file.empty())
    error->all(FLERR, "MCLocalEval PoC requires pair_file <filename>");

  const double host_cut = force->pair->cutforce;
  if (!std::isfinite(host_cut) || (host_cut <= 0.0))
    error->all(FLERR, "MCLocalEval requires a positive finite pair cutoff");

  host_q_flag = atom->q_flag ? 1 : 0;
  r_patch = (force->pair->manybody_flag ? 2.0 : 1.0) * host_cut + 1.0e-5 * host_cut;
  for (int d = 0; d < 3; ++d) {
    if (domain->periodicity[d] && (domain->prd[d] <= r_patch))
      error->all(FLERR, "MCLocalEval PoC requires periodic box length > patch radius ({:.6g})",
                 r_patch);
  }

  delete sub_lmp;
  sub_lmp = nullptr;

  const double skin = 0.05 * host_cut;
  const double seed_sep = 1.2 * host_cut;
  const double sub_half = std::max(seed_sep, r_patch) + 0.5 * host_cut + 2.0 * skin;

  LAMMPS::argv args = {"MCLocalEval", "-screen", "none", "-log", "none", "-nocite"};
  sub_lmp = new LAMMPS(args, MPI_COMM_SELF);
  sub_lmp->suffix_enable = 0;

  sub_lmp->input->one(fmt::format("units {}", update->unit_style));
  sub_lmp->input->one("dimension 3");
  sub_lmp->input->one("boundary f f f");
  sub_lmp->input->one(host_q_flag ? "atom_style charge" : "atom_style atomic");
  sub_lmp->input->one("atom_modify map array");
  sub_lmp->input->one("newton on");
  sub_lmp->input->one(fmt::format("region _mc block {:.12g} {:.12g} {:.12g} {:.12g} {:.12g} {:.12g} units box",
                                  -sub_half, sub_half, -sub_half, sub_half, -sub_half, sub_half));
  sub_lmp->input->one(fmt::format("create_box {} _mc", atom->ntypes));

  if (atom->labelmapflag && atom->lmap) {
    for (int t = 1; t <= atom->ntypes; ++t) {
      const std::string &lbl = atom->lmap->find_label(t, Atom::ATOM);
      if (!lbl.empty())
        sub_lmp->input->one(fmt::format("labelmap atom {} \"{}\"", t, lbl));
    }
  }
  auto copy_masses = [&]() {
    for (int t = 1; t <= atom->ntypes; ++t)
      if (atom->mass && atom->mass_setflag && atom->mass_setflag[t])
        sub_lmp->atom->set_mass(FLERR, t, atom->mass[t]);
  };
  copy_masses();
  sub_lmp->force->dielectric = force->dielectric;

  // Load identical pair_style / pair_coeff setup from shared snippet (zero core LAMMPS diff)
  sub_lmp->input->file(pair_file.c_str());
  copy_masses();

  // Seed 2 non-interacting atoms beyond cutoff so pair->init_style() runs cleanly
  sub_lmp->input->one("create_atoms 1 single 0.0 0.0 0.0 units box");
  sub_lmp->input->one(fmt::format("create_atoms {} single {:.12g} 0.0 0.0 units box",
                                  (atom->ntypes >= 2) ? 2 : 1, seed_sep));
  sub_lmp->input->one(fmt::format("neighbor {:.8g} bin", skin));
  sub_lmp->input->one("neigh_modify delay 0 every 1 check no one 20000 page 200000");
  sub_lmp->input->one("run 0 post no");

  if (!sub_lmp->force->pair || sub_lmp->force->kspace || sub_lmp->force->pair->tail_flag ||
      !sub_lmp->modify->get_fix_list().empty())
    error->all(FLERR, "MCLocalEval companion pair_file setup is incompatible with PoC scope");
  const double sub_cut = sub_lmp->force->pair->cutforce;
  if (std::fabs(sub_cut - host_cut) > 1.0e-12 * (1.0 + std::fabs(host_cut)))
    error->all(FLERR, "MCLocalEval pair_file cutoff ({:.8g}) disagrees with host ({:.8g})",
               sub_cut, host_cut);
}

void MCLocalEval::extract_sphere(const double center[3], int probe_idx, int flip_idx, int flip_type,
                                 double flip_q, std::vector<PatchAtom> &out) const
{
  out.clear();
  const double *prd = domain->prd;
  for (int d = 0; d < 3; ++d) {
    if (domain->periodicity[d] && (prd[d] <= r_patch))
      error->all(FLERR, "MCLocalEval periodic box length <= patch radius");
  }
  const double r2 = r_patch * r_patch;
  const double *hprd = domain->prd_half;
  const int xp = domain->xperiodic, yp = domain->yperiodic, zp = domain->zperiodic;
  const int nx = (xp && r_patch >= hprd[0]) ? static_cast<int>(std::ceil(r_patch / prd[0])) : 0;
  const int ny = (yp && r_patch >= hprd[1]) ? static_cast<int>(std::ceil(r_patch / prd[1])) : 0;
  const int nz = (zp && r_patch >= hprd[2]) ? static_cast<int>(std::ceil(r_patch / prd[2])) : 0;

  double **x = atom->x;
  int *type = atom->type;
  double *q = atom->q;
  for (int i = 0; i < atom->nlocal; ++i) {
    double dx0 = x[i][0] - center[0], dy0 = x[i][1] - center[1], dz0 = x[i][2] - center[2];
    if (xp) { if (dx0 > hprd[0]) dx0 -= prd[0]; else if (dx0 < -hprd[0]) dx0 += prd[0]; }
    if (yp) { if (dy0 > hprd[1]) dy0 -= prd[1]; else if (dy0 < -hprd[1]) dy0 += prd[1]; }
    if (zp) { if (dz0 > hprd[2]) dz0 -= prd[2]; else if (dz0 < -hprd[2]) dz0 += prd[2]; }
    const int t = (i == flip_idx) ? flip_type : type[i];
    const double qi = host_q_flag ? ((i == flip_idx) ? flip_q : q[i]) : 0.0;
    for (int ix = -nx; ix <= nx; ++ix) {
      const double dx = dx0 + ix * prd[0];
      if (dx * dx > r2) continue;
      for (int iy = -ny; iy <= ny; ++iy) {
        const double dy = dy0 + iy * prd[1];
        if (dx * dx + dy * dy > r2) continue;
        for (int iz = -nz; iz <= nz; ++iz) {
          const double dz = dz0 + iz * prd[2];
          if (dx * dx + dy * dy + dz * dz <= r2)
            out.push_back({{dx, dy, dz}, qi, t, (i == probe_idx && !ix && !iy && !iz) ? 1 : 0});
        }
      }
    }
  }
}

double MCLocalEval::eval_modify_cluster(const std::vector<PatchAtom> &atoms, int newtype,
                                        double newq) const
{
  Atom *sa = sub_lmp->atom;
  Pair *sp = sub_lmp->force->pair;
  const int eflag = ENERGY_GLOBAL | ENERGY_ATOM | ENERGY_ONLY;
  const int n = static_cast<int>(atoms.size());

  auto eval_sub = [&]() {
    sub_lmp->comm->borders();
    sub_lmp->neighbor->build(1);
    const int ntot = sa->nlocal + sa->nghost;
    if ((ntot > 0) && sa->f)
      std::memset(&sa->f[0][0], 0, static_cast<std::size_t>(ntot) * 3 * sizeof(double));
    sp->compute(eflag, VIRIAL_NONE);
  };

  if (sa->map_style != Atom::MAP_NONE) sa->map_clear();
  sa->nlocal = sa->nghost = 0;
  sa->natoms = n;
  sa->tag_enable = 1;
  int probe = -1;
  for (int i = 0; i < n; ++i) {
    double pos[3] = {atoms[i].x[0], atoms[i].x[1], atoms[i].x[2]};
    sa->avec->create_atom(atoms[i].type, pos);
    const int k = sa->nlocal - 1;
    sa->tag[k] = static_cast<tagint>(k + 1);
    if (host_q_flag) sa->q[k] = atoms[i].q;
    if (atoms[i].is_probe) probe = k;
  }
  if (probe < 0) error->one(FLERR, "MCLocalEval probe atom missing from extracted cluster");
  if (sa->map_style != Atom::MAP_NONE) {
    sa->map_init(1);
    sa->map_set();
  }

  // State 0
  eval_sub();
  const double e0_tot = sp->eng_vdwl + sp->eng_coul;
  std::vector<double> e0;
  double e0_sum = 0.0;
  if (sp->eatom) {
    e0.assign(sp->eatom, sp->eatom + n);
    for (int i = 0; i < n; ++i) e0_sum += e0[i];
  }

  // State 1: flip only the probe atom inside companion instance
  sa->type[probe] = newtype;
  if (host_q_flag) sa->q[probe] = newq;
  eval_sub();
  const double e1_tot = sp->eng_vdwl + sp->eng_coul;

  // Use per-atom diff only when eatom tally matches total pair energy (guards non-tallying styles)
  if (!e0.empty() && sp->eatom) {
    double e1_sum = 0.0, dE_atom = 0.0;
    for (int i = 0; i < n; ++i) {
      e1_sum += sp->eatom[i];
      dE_atom += sp->eatom[i] - e0[i];
    }
    const double tol0 = 1.0e-8 * (1.0 + std::fabs(e0_tot));
    const double tol1 = 1.0e-8 * (1.0 + std::fabs(e1_tot));
    if ((std::fabs(e0_sum - e0_tot) <= tol0) && (std::fabs(e1_sum - e1_tot) <= tol1))
      return dE_atom;
  }
  return e1_tot - e0_tot;
}

double MCLocalEval::delta_modify(int idx, int newtype, double newq)
{
  std::vector<PatchAtom> patch;
  extract_sphere(atom->x[idx], idx, -1, 0, 0.0, patch);
  return eval_modify_cluster(patch, newtype, newq);
}

double MCLocalEval::delta_swap2(int i, int j, int newtype_i, int newtype_j, double newq_i,
                                double newq_j)
{
  // Exact two-step telescoping: dE = dE(flip i) + dE(flip j | i already flipped)
  std::vector<PatchAtom> p1, p2;
  extract_sphere(atom->x[i], i, -1, 0, 0.0, p1);
  extract_sphere(atom->x[j], j, i, newtype_i, newq_i, p2);
  return eval_modify_cluster(p1, newtype_i, newq_i) + eval_modify_cluster(p2, newtype_j, newq_j);
}
