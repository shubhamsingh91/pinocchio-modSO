//
// Copyright (c) 2026 INRIA
//

#pragma once

#include "pinocchio/multibody.hpp"

namespace pinocchio
{

  ///
  /// \brief Preallocated workspace for computeModRNEASecondOrderDerivativesHandRolled.
  ///
  /// Holds, for every joint, the body-frame motion/force quantities of the
  /// forward and backward passes and their tangents (6 x nv each). It is
  /// allocated once per model so that the algorithm itself does not allocate.
  ///
  template<typename _Scalar, int _Options>
  struct ModRNEASecondOrderHandRolledWorkspaceTpl
  {
    typedef _Scalar Scalar;
    enum
    {
      Options = _Options
    };
    typedef MotionTpl<Scalar, Options> Motion;
    typedef ForceTpl<Scalar, Options> Force;
    typedef Eigen::Matrix<Scalar, 6, Eigen::Dynamic, Options> Matrix6x;

    // Per-joint body-frame quantities.
    container::aligned_vector<Motion> vp, ap, wp, v, a, w, vJ;
    container::aligned_vector<Force> h, z, f;

    // Motion-type tangents (columns = generalized coordinates).
    std::vector<Matrix6x> dv_dq, dw_dq, da_dq_p, da_dq, dv_dqd, da_dqdd;
    // Force-type tangents.
    std::vector<Matrix6x> dh_dq, dz_dq, df_dq, dz_dqd, df_dqdd;

    // Local motion subspaces (column-stacked) and temporaries.
    Matrix6x S, tmpM, tmpF;

    template<template<typename, int> class JointCollectionTpl>
    explicit ModRNEASecondOrderHandRolledWorkspaceTpl(
      const ModelTpl<Scalar, Options, JointCollectionTpl> & model)
    {
      const std::size_t nj = (std::size_t)model.njoints;
      const Eigen::DenseIndex nv = model.nv;
      vp.assign(nj, Motion::Zero());
      ap.assign(nj, Motion::Zero());
      wp.assign(nj, Motion::Zero());
      v.assign(nj, Motion::Zero());
      a.assign(nj, Motion::Zero());
      w.assign(nj, Motion::Zero());
      vJ.assign(nj, Motion::Zero());
      h.assign(nj, Force::Zero());
      z.assign(nj, Force::Zero());
      f.assign(nj, Force::Zero());
      const Matrix6x zero = Matrix6x::Zero(6, nv);
      dv_dq.assign(nj, zero);
      dw_dq.assign(nj, zero);
      da_dq_p.assign(nj, zero);
      da_dq.assign(nj, zero);
      dv_dqd.assign(nj, zero);
      da_dqdd.assign(nj, zero);
      dh_dq.assign(nj, zero);
      dz_dq.assign(nj, zero);
      df_dq.assign(nj, zero);
      dz_dqd.assign(nj, zero);
      df_dqdd.assign(nj, zero);
      S = zero;
      tmpM = zero;
      tmpF = zero;
    }
  };

  typedef ModRNEASecondOrderHandRolledWorkspaceTpl<double, 0> ModRNEASecondOrderHandRolledWorkspace;

  ///
  /// \brief C++ port of the "hand-rolled" forward-over-reverse second-order
  ///        derivatives of lambda^T tau (spatial_v2_extended,
  ///        v3/derivatives/modID_second_derivatives.m, first public 2021-04-06 in
  ///        ROAM-Lab-ND/spatial_v2_extended@eb0db66; ported from the 2021-12-28 version @3ab8d3b).
  ///
  /// The MATLAB routine applies the forward-mode chain rule to the reverse-mode
  /// accumulation of mod_ID_derivatives. This port follows it line by line in
  /// body (local) coordinates, with two differences that keep the comparison
  /// fair to it:
  ///   - it returns the same four outputs as computeModRNEASecondOrderDerivatives
  ///     (dqq, dvv, dvq, dqa). dqa is obtained with the same forward-over-reverse
  ///     construction applied along the joint acceleration; the MATLAB routine
  ///     does not return it.
  ///   - it skips the first-order by-products of the MATLAB routine (dtau_dq,
  ///     dtau_dv, the gradient) and only touches the columns of each joint's
  ///     support and subtree.
  ///
  /// Output conventions are those of computeModRNEASecondOrderDerivatives:
  /// dqq(i,j) = d2(lambda^T tau)/dq_i dq_j, dvv(i,j) = d2/dv_i dv_j,
  /// dvq(i,j) = d2/dq_i dv_j, dqa(i,j) = d2/dq_i da_j.
  /// The output matrices must be zero-initialized by the caller.
  ///
  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename ConfigVectorType,
    typename TangentVectorType1,
    typename TangentVectorType2,
    typename TangentVectorType3,
    typename MatrixType1,
    typename MatrixType2,
    typename MatrixType3,
    typename MatrixType4>
  inline void computeModRNEASecondOrderDerivativesHandRolled(
    const ModelTpl<Scalar, Options, JointCollectionTpl> & model,
    DataTpl<Scalar, Options, JointCollectionTpl> & data,
    ModRNEASecondOrderHandRolledWorkspaceTpl<Scalar, Options> & ws,
    const Eigen::MatrixBase<ConfigVectorType> & q,
    const Eigen::MatrixBase<TangentVectorType1> & v,
    const Eigen::MatrixBase<TangentVectorType2> & a,
    const Eigen::MatrixBase<TangentVectorType3> & lambda,
    const Eigen::MatrixBase<MatrixType1> & dqq,
    const Eigen::MatrixBase<MatrixType2> & dvv,
    const Eigen::MatrixBase<MatrixType3> & dvq,
    const Eigen::MatrixBase<MatrixType4> & dqa);

} // namespace pinocchio

// IWYU pragma: begin_exports
#include "pinocchio/src/algorithm/mod-rnea-second-order-derivatives-handrolled.hxx"
// IWYU pragma: end_exports
