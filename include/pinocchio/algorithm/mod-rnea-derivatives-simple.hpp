//
// Copyright (c) 2026 INRIA
//

#pragma once

#include "pinocchio/multibody.hpp"
#include "pinocchio/multibody/visitor.hpp"
#include "pinocchio/algorithm/check.hpp"

#include <vector>

namespace pinocchio
{
  ///
  /// \brief C++ port of spatial_v2_extended v3/derivatives/modID_derivatives_simple.m (gravity off, qd = 0):
  ///        grad(:, k) = d/dq [ lambda(:, k)^T M(q) qdd ] for every column k of lambda, in one O(N K) recursion.
  ///
  /// modFD_second_derivatives.m calls it with qdd = mu and lambda = [FD_q, FD_qd, FD_tau] (K = 3n) to get the three
  /// chain-rule products of the lambda^T FD second-order derivatives, B * dqdd/dq, B * dqdd/dqd and B * M^-1 with
  /// B = d2(mu^T tau)/dq da (B(j, l) = d(M mu)_l / dq_j), without any n x n by n x n product: grad = B * lambda.
  /// Everything is in the world frame, so the K-column quantities are never transformed:
  ///   forward:  a_i = a_p + J_i qdd_i,  W_i = W_p + J_i lambda_i,  Ydd_i = a_p x J_i,  f_i = oI_i a_i,  H_i = oI_i W_i
  ///   backward: grad_i = Ydd_i^T H_i + (J_i x* f_i)^T W_p,  H_p += H_i,  f_p += f_i
  /// For a joint with several coordinates (free flyer) the derivative is along Pinocchio's local tangent, as in
  /// Algorithm 2 (computeModRNEASecondOrderDerivatives), whose d2tau_dqa is B.
  ///
  template<typename _Scalar, int _Options>
  struct ModRNEADerivativesSimpleWorkspaceTpl
  {
    typedef _Scalar Scalar;
    enum
    {
      Options = _Options
    };
    typedef MotionTpl<Scalar, Options> Motion;
    typedef ForceTpl<Scalar, Options> Force;
    typedef Eigen::Matrix<Scalar, 6, Eigen::Dynamic, Options> Matrix6x;
    typedef Eigen::Matrix<Scalar, 6, 6, Options> Matrix6;

    Eigen::DenseIndex K;
    std::vector<Matrix6x> W; // 6 x K per joint: sum of J lambda over the support (W[0] = 0)
    std::vector<Matrix6x> H; // 6 x K per joint: oI W, summed over the subtree in the backward pass
    container::aligned_vector<Motion> a;
    container::aligned_vector<Force> f;
    Matrix6x J, Ydd, T; // 6 x nv: world-frame joint columns, a_p x J, J x* f
    Matrix6 oI;

    template<template<typename, int> class JointCollectionTpl>
    ModRNEADerivativesSimpleWorkspaceTpl(
      const ModelTpl<Scalar, Options, JointCollectionTpl> & model, const Eigen::DenseIndex K_)
    : K(K_)
    , W((std::size_t)model.njoints, Matrix6x::Zero(6, K_))
    , H((std::size_t)model.njoints, Matrix6x::Zero(6, K_))
    , a((std::size_t)model.njoints, Motion::Zero())
    , f((std::size_t)model.njoints, Force::Zero())
    , J(Matrix6x::Zero(6, model.nv))
    , Ydd(Matrix6x::Zero(6, model.nv))
    , T(Matrix6x::Zero(6, model.nv))
    , oI(Matrix6::Zero())
    {
    }
  };

  typedef ModRNEADerivativesSimpleWorkspaceTpl<double, 0> ModRNEADerivativesSimpleWorkspace;

  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename ConfigVectorType,
    typename TangentVectorType,
    typename MatrixType>
  struct ModRNEADerivativesSimpleForwardStep
  : public fusion::JointUnaryVisitorBase<ModRNEADerivativesSimpleForwardStep<
      Scalar,
      Options,
      JointCollectionTpl,
      ConfigVectorType,
      TangentVectorType,
      MatrixType>>
  {
    typedef ModelTpl<Scalar, Options, JointCollectionTpl> Model;
    typedef DataTpl<Scalar, Options, JointCollectionTpl> Data;
    typedef ModRNEADerivativesSimpleWorkspaceTpl<Scalar, Options> Workspace;

    typedef boost::fusion::vector<
      const Model &,
      Data &,
      Workspace &,
      const ConfigVectorType &,
      const TangentVectorType &,
      const MatrixType &>
      ArgsType;

    template<typename JointModel>
    static void algo(
      const JointModelBase<JointModel> & jmodel,
      JointDataBase<typename JointModel::JointDataDerived> & jdata,
      const Model & model,
      Data & data,
      Workspace & ws,
      const Eigen::MatrixBase<ConfigVectorType> & q,
      const Eigen::MatrixBase<TangentVectorType> & qdd,
      const Eigen::MatrixBase<MatrixType> & lambda)
    {
      typedef typename Model::JointIndex JointIndex;
      typedef typename SizeDepType<JointModel::NV>::template ColsReturn<typename Workspace::Matrix6x>::Type
        ColsBlock;

      const JointIndex i = jmodel.id();
      const JointIndex p = model.parents[i];

      jmodel.calc(jdata.derived(), q.derived());
      data.liMi[i] = model.jointPlacements[i] * jdata.M();
      if (p > 0)
        data.oMi[i] = data.oMi[p] * data.liMi[i];
      else
        data.oMi[i] = data.liMi[i];

      ColsBlock J = jmodel.jointCols(ws.J);
      J = data.oMi[i].act(jdata.S());
      ColsBlock Ydd = jmodel.jointCols(ws.Ydd);
      motionSet::motionAction(ws.a[p], J, Ydd); // Ydd = crm(a_p) S

      ws.a[i].toVector() = ws.a[p].toVector() + J * jmodel.jointVelocitySelector(qdd);
      ws.W[i] = ws.W[p];
      ws.W[i].noalias() += J * jmodel.jointRows(lambda);

      const typename Data::Inertia oI = data.oMi[i].act(model.inertias[i]);
      ws.f[i] = oI * ws.a[i];
      ws.oI = oI.matrix();
      ws.H[i].noalias() = ws.oI * ws.W[i];
    }
  };

  template<typename Scalar, int Options, template<typename, int> class JointCollectionTpl, typename MatrixType>
  struct ModRNEADerivativesSimpleBackwardStep
  : public fusion::JointUnaryVisitorBase<
      ModRNEADerivativesSimpleBackwardStep<Scalar, Options, JointCollectionTpl, MatrixType>>
  {
    typedef ModelTpl<Scalar, Options, JointCollectionTpl> Model;
    typedef ModRNEADerivativesSimpleWorkspaceTpl<Scalar, Options> Workspace;

    typedef boost::fusion::vector<const Model &, Workspace &, const MatrixType &> ArgsType;

    template<typename JointModel>
    static void algo(
      const JointModelBase<JointModel> & jmodel,
      const Model & model,
      Workspace & ws,
      const Eigen::MatrixBase<MatrixType> & grad)
    {
      typedef typename Model::JointIndex JointIndex;
      typedef typename SizeDepType<JointModel::NV>::template ColsReturn<typename Workspace::Matrix6x>::Type
        ColsBlock;

      MatrixType & grad_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType, grad);
      const JointIndex i = jmodel.id();
      const JointIndex p = model.parents[i];

      ColsBlock J = jmodel.jointCols(ws.J);
      ColsBlock Ydd = jmodel.jointCols(ws.Ydd);
      ColsBlock T = jmodel.jointCols(ws.T);

      // grad(own, :) = Ydd^T H_i + (icrf(f_i) S)^T W_p
      jmodel.jointRows(grad_).noalias() = Ydd.transpose() * ws.H[i];
      if (p > 0)
      {
        motionSet::act(J, ws.f[i], T); // T = icrf(f) S, columns s_k x* f
        jmodel.jointRows(grad_).noalias() += T.transpose() * ws.W[p];
        ws.H[p] += ws.H[i];
        ws.f[p] += ws.f[i];
      }
    }
  };

  ///
  /// \brief grad(:, k) = d/dq [ lambda(:, k)^T M(q) qdd ] for the K columns of lambda (n x K), as
  ///        modID_derivatives_simple.m. grad is n x K. data's placements (liMi, oMi) are recomputed at q.
  ///
  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename ConfigVectorType,
    typename TangentVectorType,
    typename MatrixType1,
    typename MatrixType2>
  inline void computeModRNEADerivativesSimple(
    const ModelTpl<Scalar, Options, JointCollectionTpl> & model,
    DataTpl<Scalar, Options, JointCollectionTpl> & data,
    ModRNEADerivativesSimpleWorkspaceTpl<Scalar, Options> & ws,
    const Eigen::MatrixBase<ConfigVectorType> & q,
    const Eigen::MatrixBase<TangentVectorType> & qdd,
    const Eigen::MatrixBase<MatrixType1> & lambda,
    const Eigen::MatrixBase<MatrixType2> & grad)
  {
    PINOCCHIO_CHECK_ARGUMENT_SIZE(q.size(), model.nq, "The joint configuration vector is not of right size");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(qdd.size(), model.nv, "The acceleration vector is not of right size");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(lambda.rows(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(lambda.cols(), ws.K, "lambda must have the workspace's K columns");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(grad.rows(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(grad.cols(), ws.K);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(ws.J.cols(), model.nv, "The workspace was not built for this model");
    assert(model.check(data) && "data is not consistent with model.");

    typedef typename ModelTpl<Scalar, Options, JointCollectionTpl>::JointIndex JointIndex;
    ws.a[0].setZero();
    ws.W[0].setZero();

    typedef ModRNEADerivativesSimpleForwardStep<
      Scalar, Options, JointCollectionTpl, ConfigVectorType, TangentVectorType, MatrixType1>
      Pass1;
    for (JointIndex i = 1; i < (JointIndex)model.njoints; ++i)
      Pass1::run(
        model.joints[i], data.joints[i],
        typename Pass1::ArgsType(model, data, ws, q.derived(), qdd.derived(), lambda.derived()));

    typedef ModRNEADerivativesSimpleBackwardStep<Scalar, Options, JointCollectionTpl, MatrixType2> Pass2;
    for (JointIndex i = (JointIndex)(model.njoints - 1); i > 0; --i)
      Pass2::run(
        model.joints[i], typename Pass2::ArgsType(model, ws, PINOCCHIO_EIGEN_CONST_CAST(MatrixType2, grad)));
  }

} // namespace pinocchio
