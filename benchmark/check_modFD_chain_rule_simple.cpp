/* check_modFD_chain_rule_simple.cpp
 * Step (c) of the lambda^T FD SO chain rule (Algorithm 2 via chain rule), two ways:
 *   dense:  B * [dqdd/dq, dqdd/dqd, M^-1] as n x n by n x n products (what bench_modFD_SO.cpp times),
 *   simple: one O(N n) pass, computeModRNEADerivativesSimple (port of spatial_v2_extended
 *           modID_derivatives_simple.m, as used by modFD_second_derivatives.m),
 * with B = d2(mu^T tau)/dq da from Algorithm 2 (computeModRNEASecondOrderDerivatives), mu = M^-1 lambda.
 * Same random-state protocol as bench_modFD_SO.cpp; every call is made twice on the same workspace.
 * Run from bin/ so that ../models/<robot>.urdf resolves.
 */

#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/aba.hpp"
#include "pinocchio/algorithm/aba-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-derivatives-simple.hpp"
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
    Data data(model), data_s(model);
    const int nv = model.nv;
    ModRNEADerivativesSimpleWorkspace ws(model, 3 * nv);
    double err = 0, ref = 0;
    for (int k = 0; k < n_points; ++k)
    {
      const VectorXd q = randomConfiguration(model, -VectorXd::Ones(model.nq), VectorXd::Ones(model.nq));
      const VectorXd v = VectorXd::Random(nv), tau = VectorXd::Random(nv), lam_fd = VectorXd::Random(nv);
      const VectorXd qdd = aba(model, data, q, v, tau);
      computeABADerivatives(model, data, q, v, tau);
      MatrixXd Minv = data.Minv;
      Minv.triangularView<Eigen::StrictlyLower>() = Minv.transpose().triangularView<Eigen::StrictlyLower>();
      const VectorXd mu = Minv * lam_fd;
      MatrixXd dqq = MatrixXd::Zero(nv, nv), dvv = dqq, dqv = dqq, dqa = dqq;
      computeModRNEASecondOrderDerivatives(model, data, q, v, qdd, mu, dqq, dvv, dqv, dqa);
      MatrixXd V(nv, 3 * nv);
      V << data.ddq_dq, data.ddq_dv, Minv;
      const MatrixXd Pd = dqa * V; // the dense products
      MatrixXd P = MatrixXd::Constant(nv, 3 * nv, 7.0);
      for (int rep = 0; rep < 2; ++rep)
        computeModRNEADerivativesSimple(model, data_s, ws, q, mu, V, P);
      err = std::max(err, (P - Pd).cwiseAbs().maxCoeff());
      ref = std::max(ref, Pd.cwiseAbs().maxCoeff());
    }
    const bool pass = err / std::max(1.0, ref) < 1e-10;
    all_pass = all_pass && pass;
    cout << left << setw(18) << (names[mm] + (with_ff ? "_f" : "")) << " nv=" << setw(3) << nv << scientific
         << setprecision(1) << "  simple pass vs dense products: max |diff| " << err << "  (max |entry| " << ref << ")"
         << (pass ? "  ok" : "  FAIL") << endl;
  }
  cout << (all_pass ? "ALL PASS" : "SOME FAILED") << endl;
  return all_pass ? 0 : 1;
}
