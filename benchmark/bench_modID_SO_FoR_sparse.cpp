/* bench_modID_SO_FoR_sparse.cpp
 * Run time of the branch-sparse FoR port (computeModRNEASecondOrderDerivativesHandRolledSparse) against the
 * dense-prefix FoR port (computeModRNEASecondOrderDerivativesHandRolled, the "Hand-rolled FoR" bar of the
 * lambda^T paper) and Algorithm 2 (computeModRNEASecondOrderDerivatives), on the paper's five models.
 * Protocol of bench_modID_SO.cpp: NBT random states (default 100000), outputs zeroed before every call, mean
 * per call; here every bar is timed in each of R interleaved rounds (default 3) and the median is reported.
 * Turbo Boost must be off (checked). Build: CXX=clang++-14 benchmark/build_modSO.sh bench_modID_SO_FoR_sparse
 * Run from bin/: ./bench_modID_SO_FoR_sparse [NBT] [rounds]
 */

#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives-handrolled-sparse.hpp"
#include "pinocchio/parsers/urdf.hpp"
#include "pinocchio/utils/timer.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace std;
using namespace Eigen;
using namespace pinocchio;

static double median(vector<double> x)
{
  sort(x.begin(), x.end());
  return x[x.size() / 2];
}

int main(int argc, char ** argv)
{
  const size_t NBT = argc > 1 ? (size_t)atol(argv[1]) : 100000;
  const int R = argc > 2 ? atoi(argv[2]) : 3;
  int no_turbo = -1;
  {
    ifstream f("/sys/devices/system/cpu/intel_pstate/no_turbo");
    if (f)
      f >> no_turbo;
  }
  cout << "lambda^T ID SO: Algorithm 2 vs FoR port (dense prefix) vs FoR port (branch-sparse); us per call, mean over "
       << NBT << " random states, median of " << R << " interleaved rounds\nTurbo Boost: intel_pstate/no_turbo = "
       << no_turbo << "\n";
  if (no_turbo != 1)
  {
    cout << "Turbo Boost is on (or unknown): not timing.\n";
    return 2;
  }
  PinocchioTicToc timer(PinocchioTicToc::US);
  const string names[] = {"double_pendulum", "ur3_robot", "hyq", "atlas", "talos_full_v2"};
  cout << "\nmodel               nv   Alg.2   FoR dense   FoR sparse   dense/sparse   sparse/Alg.2\n";
  for (int mm = 0; mm < 5; ++mm)
  {
    Model model;
    const bool with_ff = (mm >= 2);
    const string filename = "../models/" + names[mm] + ".urdf";
    if (with_ff)
      pinocchio::urdf::buildModel(filename, JointModelFreeFlyer(), model);
    else
      pinocchio::urdf::buildModel(filename, model);
    Data data(model);
    const int nv = model.nv;
    ModRNEASecondOrderHandRolledWorkspace ws_hr(model);
    ModRNEASecondOrderHandRolledSparseWorkspace ws_sp(model);
    MatrixXd A = MatrixXd::Zero(nv, nv), B = A, C = A, D = A;
    srand(42);
    PINOCCHIO_ALIGNED_STD_VECTOR(VectorXd) qs(NBT), vs(NBT), as(NBT), ls(NBT);
    const VectorXd qmax = VectorXd::Ones(model.nq);
    for (size_t i = 0; i < NBT; ++i)
    {
      qs[i] = randomConfiguration(model, -qmax, qmax);
      vs[i] = VectorXd::Random(nv);
      as[i] = VectorXd::Random(nv);
      ls[i] = VectorXd::Random(nv);
    }
    auto run = [&](const int b) {
      timer.tic();
      SMOOTH(NBT)
      {
        A.setZero(); B.setZero(); C.setZero(); D.setZero();
        const size_t i = _smooth;
        if (b == 0)
          computeModRNEASecondOrderDerivatives(model, data, qs[i], vs[i], as[i], ls[i], A, B, C, D);
        else if (b == 1)
          computeModRNEASecondOrderDerivativesHandRolled(model, data, ws_hr, qs[i], vs[i], as[i], ls[i], A, B, C, D);
        else
          computeModRNEASecondOrderDerivativesHandRolledSparse(
            model, data, ws_sp, qs[i], vs[i], as[i], ls[i], A, B, C, D);
      }
      return timer.toc() / (double)NBT;
    };
    for (int b = 0; b < 3; ++b) // warm-up
      for (size_t i = 0; i < min<size_t>(NBT, 1000); ++i)
      {
        A.setZero(); B.setZero(); C.setZero(); D.setZero();
        if (b == 0)
          computeModRNEASecondOrderDerivatives(model, data, qs[i], vs[i], as[i], ls[i], A, B, C, D);
        else if (b == 1)
          computeModRNEASecondOrderDerivativesHandRolled(model, data, ws_hr, qs[i], vs[i], as[i], ls[i], A, B, C, D);
        else
          computeModRNEASecondOrderDerivativesHandRolledSparse(
            model, data, ws_sp, qs[i], vs[i], as[i], ls[i], A, B, C, D);
      }
    vector<vector<double>> t(3);
    for (int r = 0; r < R; ++r)
      for (int b = 0; b < 3; ++b)
        t[b].push_back(run(b));
    const double a2 = median(t[0]), hr = median(t[1]), sp = median(t[2]);
    cout << left << setw(18) << (names[mm] + (with_ff ? "_f" : "")) << right << setw(4) << nv << fixed
         << setprecision(2) << setw(9) << a2 << setw(12) << hr << setw(13) << sp << setw(14) << hr / sp << setw(15)
         << sp / a2 << "\n    rounds (Alg.2; dense; sparse):";
    for (int r = 0; r < R; ++r)
      cout << " " << t[0][r] << ";" << t[1][r] << ";" << t[2][r];
    cout << endl;
  }
  return 0;
}
