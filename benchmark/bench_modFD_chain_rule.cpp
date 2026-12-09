/* bench_modFD_chain_rule.cpp
 * Run time of step (c) of the lambda^T FD SO chain rule, dense products vs the O(N n) pass of
 * modID_derivatives_simple.m (computeModRNEADerivativesSimple), alone and inside the full "Mod FD SO
 * analytical" pipeline of bench_modFD_SO.cpp (ABA, ABA FO derivatives, mu = M^-1 lambda, Algorithm 2, step (c)).
 * The dense pipeline is the one bench_modFD_SO.cpp times, line for line; the other replaces only step (c).
 * NBT random states (default 100000), mean per call, median of R interleaved rounds (default 3).
 * Step (c) alone cycles over 32 precomputed states. Turbo Boost must be off (checked).
 * Build: CXX=clang++-14 benchmark/build_modSO.sh bench_modFD_chain_rule ; run from bin/: ./bench_modFD_chain_rule [NBT] [R]
 */

#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/aba.hpp"
#include "pinocchio/algorithm/aba-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-second-order-derivatives.hpp"
#include "pinocchio/algorithm/mod-rnea-derivatives-simple.hpp"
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
  cout << "lambda^T FD SO, step (c): dense n x n products vs the modID_derivatives_simple pass; us per call, mean over "
       << NBT << " calls, median of " << R << " interleaved rounds\nTurbo Boost: intel_pstate/no_turbo = " << no_turbo
       << "\n";
  if (no_turbo != 1)
  {
    cout << "Turbo Boost is on (or unknown): not timing.\n";
    return 2;
  }
  PinocchioTicToc timer(PinocchioTicToc::US);
  volatile double sink = 0;
  const string names[] = {"double_pendulum", "ur3_robot", "hyq", "atlas", "talos_full_v2"};
  cout << "\nmodel               nv   (c) dense   (c) pass   ratio   pipeline dense   pipeline pass   ratio\n";
  for (int mm = 0; mm < 5; ++mm)
  {
    Model model;
    const bool with_ff = (mm >= 2);
    const string filename = "../models/" + names[mm] + ".urdf";
    if (with_ff)
      pinocchio::urdf::buildModel(filename, JointModelFreeFlyer(), model);
    else
      pinocchio::urdf::buildModel(filename, model);
    Data data(model), data2(model);
    const int nv = model.nv;
    ModRNEADerivativesSimpleWorkspace ws(model, 3 * nv);
    srand(42);
    PINOCCHIO_ALIGNED_STD_VECTOR(VectorXd) qs(NBT), qdots(NBT), taus(NBT), mus(NBT);
    const VectorXd qmax = VectorXd::Ones(model.nq);
    for (size_t i = 0; i < NBT; ++i)
    {
      qs[i] = randomConfiguration(model, -qmax, qmax);
      qdots[i] = VectorXd::Random(nv);
      taus[i] = VectorXd::Random(nv);
      mus[i] = VectorXd::Random(nv);
    }
    MatrixXd d2tau_dqq = MatrixXd::Zero(nv, nv), d2tau_dvv = d2tau_dqq, d2tau_dqv = d2tau_dqq, d2tau_dqa = d2tau_dqq;
    MatrixXd V(nv, 3 * nv), P(nv, 3 * nv);

    // inputs of step (c) for 32 states
    const int NS = 32;
    vector<MatrixXd> S_dqa(NS), S_dq(NS), S_dv(NS), S_Minv(NS);
    vector<VectorXd> S_q(NS), S_lam(NS);
    for (int s = 0; s < NS; ++s)
    {
      const VectorXd qdd = aba(model, data, qs[s], qdots[s], taus[s]);
      computeABADerivatives(model, data, qs[s], qdots[s], taus[s]);
      S_Minv[s] = data.Minv;
      S_Minv[s].triangularView<Eigen::StrictlyLower>() = S_Minv[s].transpose().triangularView<Eigen::StrictlyLower>();
      S_lam[s] = S_Minv[s] * mus[s];
      d2tau_dqq.setZero(); d2tau_dvv.setZero(); d2tau_dqv.setZero(); d2tau_dqa.setZero();
      computeModRNEASecondOrderDerivatives(model, data, qs[s], qdots[s], qdd, S_lam[s], d2tau_dqq, d2tau_dvv, d2tau_dqv, d2tau_dqa);
      S_dqa[s] = d2tau_dqa; S_dq[s] = data.ddq_dq; S_dv[s] = data.ddq_dv; S_q[s] = qs[s];
    }

    auto run = [&](const int b) {
      timer.tic();
      if (b == 0) // step (c) as bench_modFD_SO.cpp does it
      {
        SMOOTH(NBT)
        {
          const int s = (int)(_smooth % NS);
          MatrixXd dqq_t = -S_dqa[s] * S_dq[s] - S_dq[s].transpose() * S_dqa[s].transpose();
          MatrixXd dqv_t = -S_dqa[s] * S_dv[s];
          MatrixXd dqtau_t = -S_dqa[s] * S_Minv[s];
          sink = sink + dqq_t(0, 0) + dqv_t(0, 0) + dqtau_t(0, 0);
        }
      }
      else if (b == 1) // step (c) by the simple pass
      {
        SMOOTH(NBT)
        {
          const int s = (int)(_smooth % NS);
          V << S_dq[s], S_dv[s], S_Minv[s];
          computeModRNEADerivativesSimple(model, data2, ws, S_q[s], S_lam[s], V, P);
          MatrixXd dqq_t = -P.leftCols(nv) - P.leftCols(nv).transpose();
          MatrixXd dqv_t = -P.middleCols(nv, nv);
          MatrixXd dqtau_t = -P.rightCols(nv);
          sink = sink + dqq_t(0, 0) + dqv_t(0, 0) + dqtau_t(0, 0);
        }
      }
      else // full pipeline; b == 2 dense (bench_modFD_SO.cpp "Mod FD SO analytical"), b == 3 simple pass
      {
        SMOOTH(NBT)
        {
          VectorXd qddot_t = aba(model, data, qs[_smooth], qdots[_smooth], taus[_smooth]);
          computeABADerivatives(model, data, qs[_smooth], qdots[_smooth], taus[_smooth]);
          MatrixXd Minv_t = data.Minv;
          Minv_t.triangularView<Eigen::StrictlyLower>() = Minv_t.transpose().triangularView<Eigen::StrictlyLower>();
          VectorXd lambda_t = Minv_t * mus[_smooth];
          d2tau_dqq.setZero(); d2tau_dvv.setZero(); d2tau_dqv.setZero(); d2tau_dqa.setZero();
          computeModRNEASecondOrderDerivatives(model, data, qs[_smooth], qdots[_smooth], qddot_t, lambda_t, d2tau_dqq,
                                               d2tau_dvv, d2tau_dqv, d2tau_dqa);
          if (b == 2)
          {
            MatrixXd dqq_t = -d2tau_dqq - d2tau_dqa * data.ddq_dq - data.ddq_dq.transpose() * d2tau_dqa.transpose();
            MatrixXd dvv_t = -d2tau_dvv;
            MatrixXd dqv_t = -d2tau_dqv - d2tau_dqa * data.ddq_dv;
            MatrixXd dqtau_t = -d2tau_dqa * Minv_t;
            sink = sink + dqq_t(0, 0) + dvv_t(0, 0) + dqv_t(0, 0) + dqtau_t(0, 0);
          }
          else
          {
            V << data.ddq_dq, data.ddq_dv, Minv_t;
            computeModRNEADerivativesSimple(model, data2, ws, qs[_smooth], lambda_t, V, P);
            MatrixXd dqq_t = -d2tau_dqq - P.leftCols(nv) - P.leftCols(nv).transpose();
            MatrixXd dvv_t = -d2tau_dvv;
            MatrixXd dqv_t = -d2tau_dqv - P.middleCols(nv, nv);
            MatrixXd dqtau_t = -P.rightCols(nv);
            sink = sink + dqq_t(0, 0) + dvv_t(0, 0) + dqv_t(0, 0) + dqtau_t(0, 0);
          }
        }
      }
      return timer.toc() / (double)NBT;
    };
    vector<vector<double>> t(4);
    for (int r = 0; r < R; ++r)
      for (int b = 0; b < 4; ++b)
        t[b].push_back(run(b));
    const double c0 = median(t[0]), c1 = median(t[1]), p0 = median(t[2]), p1 = median(t[3]);
    cout << left << setw(18) << (names[mm] + (with_ff ? "_f" : "")) << right << setw(4) << nv << fixed << setprecision(2)
         << setw(12) << c0 << setw(11) << c1 << setw(8) << c0 / c1 << setw(17) << p0 << setw(16) << p1 << setw(8)
         << p0 / p1 << "\n    rounds ((c) dense; (c) pass; pipeline dense; pipeline pass):";
    for (int r = 0; r < R; ++r)
      cout << " " << t[0][r] << ";" << t[1][r] << ";" << t[2][r] << ";" << t[3][r];
    cout << endl;
  }
  cout << "(sink " << (double)sink << ")\n";
  return 0;
}
