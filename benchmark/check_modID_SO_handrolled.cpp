/* check_modID_SO_handrolled.cpp
 * Correctness check: hand-rolled forward-over-reverse port
 * (computeModRNEASecondOrderDerivativesHandRolled, from spatial_v2_extended
 * modID_second_derivatives.m) against our analytical algorithm
 * (computeModRNEASecondOrderDerivatives), which is itself checked against
 * CasADi in bench_modID_SO_accuracy.cpp.
 *
 * Run from bin/ so that ../models/<robot>.urdf resolves.
 */

#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives-handrolled.hpp"
#include "pinocchio/parsers/urdf.hpp"

#include <iostream>
#include <iomanip>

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

    Data data(model), data_hr(model);
    ModRNEASecondOrderHandRolledWorkspace ws(model);
    const int nv = model.nv;

    double max_err[4] = {0, 0, 0, 0};
    double max_ref[4] = {0, 0, 0, 0};
    for (int k = 0; k < n_points; ++k)
    {
      const VectorXd q = randomConfiguration(model, -VectorXd::Ones(model.nq), VectorXd::Ones(model.nq));
      const VectorXd v = VectorXd::Random(nv), a = VectorXd::Random(nv), lambda = VectorXd::Random(nv);

      MatrixXd R[4], H[4];
      for (int m = 0; m < 4; ++m)
      {
        R[m] = MatrixXd::Zero(nv, nv);
        H[m] = MatrixXd::Zero(nv, nv);
      }
      computeModRNEASecondOrderDerivatives(model, data, q, v, a, lambda, R[0], R[1], R[2], R[3]);
      computeModRNEASecondOrderDerivativesHandRolled(
        model, data_hr, ws, q, v, a, lambda, H[0], H[1], H[2], H[3]);
      // call twice to make sure no state leaks between calls
      for (int m = 0; m < 4; ++m)
        H[m].setZero();
      computeModRNEASecondOrderDerivativesHandRolled(
        model, data_hr, ws, q, v, a, lambda, H[0], H[1], H[2], H[3]);

      for (int m = 0; m < 4; ++m)
      {
        max_err[m] = std::max(max_err[m], (H[m] - R[m]).cwiseAbs().maxCoeff());
        max_ref[m] = std::max(max_ref[m], R[m].cwiseAbs().maxCoeff());
      }
    }

    const char * mat[] = {"dqq", "dvv", "dvq", "dqa"};
    cout << left << setw(18) << (names[mm] + (with_ff ? "_f" : "")) << " nv=" << setw(3) << nv;
    for (int m = 0; m < 4; ++m)
    {
      const double rel = max_err[m] / std::max(1.0, max_ref[m]);
      const bool pass = rel < 1e-9;
      all_pass = all_pass && pass;
      cout << "  " << mat[m] << " " << scientific << setprecision(1) << max_err[m] << (pass ? " ok" : " FAIL");
    }
    cout << endl;
  }
  cout << (all_pass ? "ALL PASS" : "SOME FAILED") << endl;
  return all_pass ? 0 : 1;
}
