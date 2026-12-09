/* check_modID_SO_handrolled_sparse.cpp
 * Correctness check of the branch-sparse FoR port (computeModRNEASecondOrderDerivativesHandRolledSparse)
 * against the dense-prefix FoR port (computeModRNEASecondOrderDerivativesHandRolled) and against
 * Algorithm 2 (computeModRNEASecondOrderDerivatives), on the five models of the lambda^T paper.
 * Each call is made twice on the same workspace, to make sure no state leaks between calls.
 * Run from bin/ so that ../models/<robot>.urdf resolves.
 */

#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives-handrolled-sparse.hpp"
#include "pinocchio/parsers/urdf.hpp"

#include <iomanip>
#include <iostream>

using namespace std;
using namespace Eigen;
using namespace pinocchio;

int main()
{
  const string names[] = {"double_pendulum", "ur3_robot", "hyq", "atlas", "talos_full_v2"};
  const int n_points = 20;
  bool all_pass = true;
  for (int mm = 0; mm < 5; ++mm)
  {
    Model model;
    const bool with_ff = (mm >= 2);
    const string filename = "../models/" + names[mm] + ".urdf";
    if (with_ff)
      pinocchio::urdf::buildModel(filename, JointModelFreeFlyer(), model);
    else
      pinocchio::urdf::buildModel(filename, model);
    Data data(model), data_hr(model), data_sp(model);
    ModRNEASecondOrderHandRolledWorkspace ws_hr(model);
    ModRNEASecondOrderHandRolledSparseWorkspace ws_sp(model);
    const int nv = model.nv;
    double e_ref = 0, e_hr = 0, ref = 0;
    for (int k = 0; k < n_points; ++k)
    {
      const VectorXd q = randomConfiguration(model, -VectorXd::Ones(model.nq), VectorXd::Ones(model.nq));
      const VectorXd v = VectorXd::Random(nv), a = VectorXd::Random(nv), lambda = VectorXd::Random(nv);
      MatrixXd R[4], H[4], P[4];
      for (int m = 0; m < 4; ++m)
        R[m] = H[m] = P[m] = MatrixXd::Zero(nv, nv);
      computeModRNEASecondOrderDerivatives(model, data, q, v, a, lambda, R[0], R[1], R[2], R[3]);
      computeModRNEASecondOrderDerivativesHandRolled(model, data_hr, ws_hr, q, v, a, lambda, H[0], H[1], H[2], H[3]);
      for (int rep = 0; rep < 2; ++rep)
      {
        for (int m = 0; m < 4; ++m)
          P[m].setZero();
        computeModRNEASecondOrderDerivativesHandRolledSparse(
          model, data_sp, ws_sp, q, v, a, lambda, P[0], P[1], P[2], P[3]);
      }
      for (int m = 0; m < 4; ++m)
      {
        e_ref = std::max(e_ref, (P[m] - R[m]).cwiseAbs().maxCoeff());
        e_hr = std::max(e_hr, (P[m] - H[m]).cwiseAbs().maxCoeff());
        ref = std::max(ref, R[m].cwiseAbs().maxCoeff());
      }
    }
    const bool pass = e_ref / std::max(1.0, ref) < 1e-9 && e_hr / std::max(1.0, ref) < 1e-12;
    all_pass = all_pass && pass;
    cout << left << setw(18) << (names[mm] + (with_ff ? "_f" : "")) << " nv=" << setw(3) << nv << scientific
         << setprecision(1) << "  sparse vs Algorithm 2: " << e_ref << "  sparse vs dense-prefix port: " << e_hr
         << "  (max |entry| " << ref << ")" << (pass ? "  ok" : "  FAIL") << endl;
  }
  cout << (all_pass ? "ALL PASS" : "SOME FAILED") << endl;
  return all_pass ? 0 : 1;
}
