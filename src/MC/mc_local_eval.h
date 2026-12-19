/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifndef LMP_MC_LOCAL_EVAL_H
#define LMP_MC_LOCAL_EVAL_H

#include "pointers.h"

namespace LAMMPS_NS {

// Minimal single-rank PoC: extract local cluster -> companion MPI_COMM_SELF LAMMPS -> dE

class MCLocalEval : protected Pointers {
 public:
  MCLocalEval(LAMMPS *lmp, const std::string &pair_file_in);
  ~MCLocalEval() override;

  void init();
  double delta_modify(int idx, int newtype, double newq);
  double delta_swap2(int i, int j, int newtype_i, int newtype_j, double newq_i, double newq_j);

 private:
  struct PatchAtom {
    double x[3];
    double q;
    int type;
    int is_probe;
  };

  LAMMPS *sub_lmp;
  std::string pair_file;
  double r_patch;
  int host_q_flag;

  void extract_sphere(const double center[3], int probe_idx, int flip_idx, int flip_type,
                      double flip_q, std::vector<PatchAtom> &out) const;
  double eval_modify_cluster(const std::vector<PatchAtom> &atoms, int newtype, double newq) const;
};

}    // namespace LAMMPS_NS

#endif
