//
// Copyright (c) 2026 INRIA
//

#pragma once

#include "pinocchio/algorithm/mod-rnea-second-order-derivatives-handrolled.hpp"

#include <algorithm>
#include <vector>

namespace pinocchio
{
  ///
  /// \brief Branch-sparse variant of computeModRNEASecondOrderDerivativesHandRolled (the C++ port of the
  ///        2021 hand-derived forward-over-reverse second-order derivatives of lambda^T tau).
  ///
  /// Same recursions as mod-rnea-second-order-derivatives-handrolled.hxx, statement by statement; only the
  /// columns each body carries change, from a depth-first prefix of all n coordinates to exactly the
  /// columns that can be nonzero:
  ///   - forward pass (motion-type tangents): the body's support, i.e. the joints from the base to the body,
  ///     itself included (s_i columns);
  ///   - backward pass (force-type tangents): the support plus the body's subtree (r_i columns).
  /// Summed over bodies this is O(N d) work instead of O(N n).
  ///
  /// Columns are stored compactly. Body i keeps its support columns in base-to-body order, [0, s_i), and
  /// then its descendants' columns in Pinocchio's depth-first order, [s_i, r_i). The parent's support is a
  /// prefix of the child's, so the forward propagation moves the first s_parent columns as one block; a
  /// subtree is contiguous in depth-first order, so a child's own and subtree columns, [s_parent, r_child),
  /// land in one contiguous block of the parent's descendant columns in the backward pass. Runs of columns that
  /// are contiguous in both numberings are moved and written as one block, so on a serial chain the work is
  /// that of the dense-prefix port.
  ///
  /// The output matrices must be zero-initialized by the caller: entries between joints that are not
  /// ancestor and descendant of each other are identically zero and are not written.
  ///
  template<typename _Scalar, int _Options>
  struct ModRNEASecondOrderHandRolledSparseWorkspaceTpl
  {
    typedef _Scalar Scalar;
    enum
    {
      Options = _Options
    };
    typedef MotionTpl<Scalar, Options> Motion;
    typedef ForceTpl<Scalar, Options> Force;
    typedef Eigen::Matrix<Scalar, 6, Eigen::Dynamic, Options> Matrix6x;

    /// A run of backward-pass columns that is contiguous in both numberings: first global column g, first
    /// compact column c, count n.
    struct Segment
    {
      Eigen::DenseIndex g, c, n;
    };

    std::vector<Eigen::DenseIndex> sp;     // the ancestors' coordinate count = compact offset of the own columns
    std::vector<Eigen::DenseIndex> r;      // ancestors + own + subtree count: the backward-pass columns
    std::vector<std::vector<Segment>> seg; // the r_i backward-pass columns as maximal contiguous runs

    container::aligned_vector<Motion> vp, ap, wp, v, a, w, vJ;
    container::aligned_vector<Force> h, z, f;
    std::vector<Matrix6x> dv_dq, dw_dq, da_dq_p, da_dq, dv_dqd, da_dqdd; // 6 x s_i
    std::vector<Matrix6x> dh_dq, dz_dq, df_dq, dz_dqd, df_dqdd;          // 6 x r_i
    Matrix6x S, tmpM, tmpF;

    template<template<typename, int> class JointCollectionTpl>
    explicit ModRNEASecondOrderHandRolledSparseWorkspaceTpl(
      const ModelTpl<Scalar, Options, JointCollectionTpl> & model)
    {
      typedef typename ModelTpl<Scalar, Options, JointCollectionTpl>::JointIndex JointIndex;
      const std::size_t nj = (std::size_t)model.njoints;
      sp.assign(nj, 0);
      r.assign(nj, 0);
      seg.assign(nj, std::vector<Segment>());
      Eigen::DenseIndex rmax = 1;
      for (JointIndex i = 1; i < (JointIndex)nj; ++i)
      {
        // compact order: the ancestors, base first, then own + subtree (contiguous in depth-first order);
        // a piece that continues the previous one in the global numbering joins its segment
        std::vector<Segment> & s = seg[i];
        Eigen::DenseIndex off = 0;
        const auto append = [&s, &off](const Eigen::DenseIndex g, const Eigen::DenseIndex n) {
          if (!s.empty() && s.back().g + s.back().n == g)
            s.back().n += n;
          else
            s.push_back(Segment{g, off, n});
          off += n;
        };
        for (const JointIndex k : model.supports[i])
          if (k != 0 && k != i)
            append(model.idx_vs[k], model.nvs[k]);
        sp[i] = off;
        Eigen::DenseIndex nsub = 0; // own + descendants
        for (const JointIndex k : model.subtrees[i])
          nsub += model.nvs[k];
        append(model.idx_vs[i], nsub);
        r[i] = off;
        rmax = std::max(rmax, r[i]);
      }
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
      std::vector<Matrix6x> * mot[] = {&dv_dq, &dw_dq, &da_dq_p, &da_dq, &dv_dqd, &da_dqdd};
      std::vector<Matrix6x> * frc[] = {&dh_dq, &dz_dq, &df_dq, &dz_dqd, &df_dqdd};
      for (std::vector<Matrix6x> * m : mot)
        m->assign(nj, Matrix6x());
      for (std::vector<Matrix6x> * m : frc)
        m->assign(nj, Matrix6x());
      for (JointIndex i = 1; i < (JointIndex)nj; ++i)
      {
        const Eigen::DenseIndex si = sp[i] + model.nvs[i];
        for (std::vector<Matrix6x> * m : mot)
          (*m)[i] = Matrix6x::Zero(6, si);
        for (std::vector<Matrix6x> * m : frc)
          (*m)[i] = Matrix6x::Zero(6, r[i]);
      }
      S = Matrix6x::Zero(6, model.nv);
      tmpM = Matrix6x::Zero(6, rmax);
      tmpF = Matrix6x::Zero(6, rmax);
    }
  };

  typedef ModRNEASecondOrderHandRolledSparseWorkspaceTpl<double, 0> ModRNEASecondOrderHandRolledSparseWorkspace;

  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename ConfigVectorType,
    typename TangentVectorType1,
    typename TangentVectorType2,
    typename TangentVectorType3>
  struct ModRNEASecondOrderHandRolledSparseForwardStep
  : public fusion::JointUnaryVisitorBase<ModRNEASecondOrderHandRolledSparseForwardStep<
      Scalar,
      Options,
      JointCollectionTpl,
      ConfigVectorType,
      TangentVectorType1,
      TangentVectorType2,
      TangentVectorType3>>
  {
    typedef ModelTpl<Scalar, Options, JointCollectionTpl> Model;
    typedef DataTpl<Scalar, Options, JointCollectionTpl> Data;
    typedef ModRNEASecondOrderHandRolledSparseWorkspaceTpl<Scalar, Options> Workspace;

    typedef boost::fusion::vector<
      const Model &,
      Data &,
      Workspace &,
      const ConfigVectorType &,
      const TangentVectorType1 &,
      const TangentVectorType2 &,
      const TangentVectorType3 &>
      ArgsType;

    template<typename JointModel>
    static void algo(
      const JointModelBase<JointModel> & jmodel,
      JointDataBase<typename JointModel::JointDataDerived> & jdata,
      const Model & model,
      Data & data,
      Workspace & ws,
      const Eigen::MatrixBase<ConfigVectorType> & q,
      const Eigen::MatrixBase<TangentVectorType1> & v,
      const Eigen::MatrixBase<TangentVectorType2> & a,
      const Eigen::MatrixBase<TangentVectorType3> & lambda)
    {
      typedef typename Model::JointIndex JointIndex;
      typedef typename Data::SE3 SE3;
      typedef typename Data::Inertia Inertia;
      typedef typename Workspace::Motion Motion;
      typedef typename Workspace::Force Force;
      typedef SizeDepType<JointModel::NV> SD;
      typedef typename SD::template ColsReturn<typename Workspace::Matrix6x>::Type ColsBlock;

      const JointIndex i = jmodel.id();
      const JointIndex p = model.parents[i];
      const Eigen::DenseIndex ni = jmodel.nv();
      const Eigen::DenseIndex sp = ws.sp[i], si = sp + ni, ri = ws.r[i];

      jmodel.calc(jdata.derived(), q.derived(), v.derived());
      data.liMi[i] = model.jointPlacements[i] * jdata.M();
      const SE3 & liMi = data.liMi[i];

      ColsBlock S = jmodel.jointCols(ws.S);
      S = jdata.S().matrix();
      ws.vJ[i] = jdata.v();
      Motion wJ;
      wJ = jdata.S() * jmodel.jointVelocitySelector(lambda);

      if (p > 0)
      {
        ws.vp[i] = liMi.actInv(ws.v[p]);
        ws.wp[i] = liMi.actInv(ws.w[p]);
        ws.ap[i] = liMi.actInv(ws.a[p]);
      }
      else
      {
        ws.vp[i].setZero();
        ws.wp[i].setZero();
        ws.ap[i] = liMi.actInv(-model.gravity);
      }

      // v = vp + vJ ; a = ap + crm(v) vJ + S qdd ; w = wp + wJ
      ws.v[i] = ws.vp[i] + ws.vJ[i];
      ws.w[i] = ws.wp[i] + wJ;
      ws.a[i] = ws.ap[i] + (ws.v[i] ^ ws.vJ[i]);
      ws.a[i] += jdata.S() * jmodel.jointVelocitySelector(a) + jdata.c();

      // ---- forward-mode tangents (motion type) on the support [0, si): Xup * the parent's [0, sp),
      //      then the own columns [sp, si) ----
      if (sp > 0)
      {
        motionSet::se3ActionInverse(liMi, ws.dv_dq[p].leftCols(sp), ws.dv_dq[i].leftCols(sp));
        motionSet::se3ActionInverse(liMi, ws.dw_dq[p].leftCols(sp), ws.dw_dq[i].leftCols(sp));
        motionSet::se3ActionInverse(liMi, ws.da_dq[p].leftCols(sp), ws.da_dq_p[i].leftCols(sp));
        motionSet::se3ActionInverse(liMi, ws.dv_dqd[p].leftCols(sp), ws.dv_dqd[i].leftCols(sp));
        motionSet::se3ActionInverse(liMi, ws.da_dqdd[p].leftCols(sp), ws.da_dqdd[i].leftCols(sp));
      }
      // dv_dq own cols crm(vp) S ; dw_dq own cols crm(wp) S ; da_dq_p own cols crm(ap) S
      motionSet::motionAction(ws.vp[i], S, SD::middleCols(ws.dv_dq[i], sp, ni));
      motionSet::motionAction(ws.wp[i], S, SD::middleCols(ws.dw_dq[i], sp, ni));
      motionSet::motionAction(ws.ap[i], S, SD::middleCols(ws.da_dq_p[i], sp, ni));
      // da_dq = da_dq_p - crm(vJ) dv_dq
      ws.da_dq[i].leftCols(si) = ws.da_dq_p[i].leftCols(si);
      motionSet::motionAction<RMTO>(ws.vJ[i], ws.dv_dq[i].leftCols(si), ws.da_dq[i].leftCols(si));
      // dv_dqd, da_dqdd: own cols S
      SD::middleCols(ws.dv_dqd[i], sp, ni) = S;
      SD::middleCols(ws.da_dqdd[i], sp, ni) = S;

      // ---- body forces ----
      const Inertia & I = model.inertias[i];
      const Force Iv = I * ws.v[i];
      ws.h[i] = I * ws.w[i];
      ws.z[i] = I * ws.w[i].cross(ws.v[i]) - ws.w[i].cross(Iv);
      ws.f[i] = I * ws.a[i] + ws.v[i].cross(Iv);

      // ---- force-type tangents on [0, si); the descendant columns [si, ri) are filled by the children ----
      motionSet::inertiaAction(I, ws.dw_dq[i].leftCols(si), ws.dh_dq[i].leftCols(si));
      motionSet::inertiaAction(I, ws.dv_dq[i].leftCols(si), ws.tmpF.leftCols(si));
      motionSet::motionAction(ws.w[i], ws.dv_dq[i].leftCols(si), ws.tmpM.leftCols(si));
      motionSet::motionAction<RMTO>(ws.v[i], ws.dw_dq[i].leftCols(si), ws.tmpM.leftCols(si));
      motionSet::inertiaAction(I, ws.tmpM.leftCols(si), ws.dz_dq[i].leftCols(si));
      forceSet::motionAction<RMTO>(ws.w[i], ws.tmpF.leftCols(si), ws.dz_dq[i].leftCols(si));
      motionSet::act<RMTO>(ws.dw_dq[i].leftCols(si), Iv, ws.dz_dq[i].leftCols(si));
      motionSet::inertiaAction(I, ws.da_dq[i].leftCols(si), ws.df_dq[i].leftCols(si));
      forceSet::motionAction<ADDTO>(ws.v[i], ws.tmpF.leftCols(si), ws.df_dq[i].leftCols(si));
      motionSet::act<ADDTO>(ws.dv_dq[i].leftCols(si), Iv, ws.df_dq[i].leftCols(si));
      motionSet::motionAction(ws.w[i], ws.dv_dqd[i].leftCols(si), ws.tmpM.leftCols(si));
      motionSet::inertiaAction(I, ws.tmpM.leftCols(si), ws.dz_dqd[i].leftCols(si));
      motionSet::inertiaAction(I, ws.dv_dqd[i].leftCols(si), ws.tmpF.leftCols(si));
      forceSet::motionAction<RMTO>(ws.w[i], ws.tmpF.leftCols(si), ws.dz_dqd[i].leftCols(si));
      motionSet::inertiaAction(I, ws.da_dqdd[i].leftCols(si), ws.df_dqdd[i].leftCols(si));

      if (ri > si)
      {
        ws.dh_dq[i].middleCols(si, ri - si).setZero();
        ws.dz_dq[i].middleCols(si, ri - si).setZero();
        ws.df_dq[i].middleCols(si, ri - si).setZero();
        ws.dz_dqd[i].middleCols(si, ri - si).setZero();
        ws.df_dqdd[i].middleCols(si, ri - si).setZero();
      }
    }
  };

  namespace internal
  {
    // Own rows of a row-type output (dvv; dqq and dqa with Neg): out(iv:iv+ni, relatives) = (-)S^T F, F holding
    // the joint's r_i compact backward-pass columns; one product per segment, written straight into the output.
    template<bool Neg, typename Segments, typename SType, typename FType, typename Out>
    inline void modSOSparseRows(
      const Segments & segs, const Eigen::DenseIndex iv, const SType & S, const FType & F, Out & out)
    {
      for (const auto & s : segs)
      {
        if (Neg)
          out.block(iv, s.g, S.cols(), s.n).noalias() = -S.transpose() * F.middleCols(s.c, s.n);
        else
          out.block(iv, s.g, S.cols(), s.n).noalias() = S.transpose() * F.middleCols(s.c, s.n);
      }
    }

    // Own columns of the column-type output (dvq): out(relatives, iv:iv+ni) = F^T S.
    template<typename Segments, typename SType, typename FType, typename Out>
    inline void modSOSparseCols(
      const Segments & segs, const Eigen::DenseIndex iv, const SType & S, const FType & F, Out & out)
    {
      for (const auto & s : segs)
        out.block(s.g, iv, s.n, S.cols()).noalias() = F.middleCols(s.c, s.n).transpose() * S;
    }
  } // namespace internal

  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename MatrixType1,
    typename MatrixType2,
    typename MatrixType3,
    typename MatrixType4>
  struct ModRNEASecondOrderHandRolledSparseBackwardStep
  : public fusion::JointUnaryVisitorBase<ModRNEASecondOrderHandRolledSparseBackwardStep<
      Scalar,
      Options,
      JointCollectionTpl,
      MatrixType1,
      MatrixType2,
      MatrixType3,
      MatrixType4>>
  {
    typedef ModelTpl<Scalar, Options, JointCollectionTpl> Model;
    typedef DataTpl<Scalar, Options, JointCollectionTpl> Data;
    typedef ModRNEASecondOrderHandRolledSparseWorkspaceTpl<Scalar, Options> Workspace;

    typedef boost::fusion::vector<
      const Model &,
      Data &,
      Workspace &,
      const MatrixType1 &,
      const MatrixType2 &,
      const MatrixType3 &,
      const MatrixType4 &>
      ArgsType;

    template<typename JointModel>
    static void algo(
      const JointModelBase<JointModel> & jmodel,
      const Model & model,
      Data & data,
      Workspace & ws,
      const Eigen::MatrixBase<MatrixType1> & dqq,
      const Eigen::MatrixBase<MatrixType2> & dvv,
      const Eigen::MatrixBase<MatrixType3> & dvq,
      const Eigen::MatrixBase<MatrixType4> & dqa)
    {
      typedef typename Model::JointIndex JointIndex;
      typedef typename Data::SE3 SE3;
      typedef SizeDepType<JointModel::NV> SD;
      typedef typename SD::template ColsReturn<typename Workspace::Matrix6x>::Type ColsBlock;

      MatrixType1 & dqq_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType1, dqq);
      MatrixType2 & dvv_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType2, dvv);
      MatrixType3 & dvq_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType3, dvq);
      MatrixType4 & dqa_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType4, dqa);

      const JointIndex i = jmodel.id();
      const JointIndex p = model.parents[i];
      const Eigen::DenseIndex iv = jmodel.idx_v();
      const Eigen::DenseIndex ni = jmodel.nv();
      const Eigen::DenseIndex sp = ws.sp[i], si = sp + ni, ri = ws.r[i];
      const SE3 & liMi = data.liMi[i];

      ColsBlock S = jmodel.jointCols(ws.S);

      // z = z + crf(vJ) h ; dz_dq = dz_dq + crf(vJ) dh_dq ; dz_dqd(:,own) += icrf(h) S
      ws.z[i] += ws.vJ[i].cross(ws.h[i]);
      forceSet::motionAction<ADDTO>(ws.vJ[i], ws.dh_dq[i].leftCols(ri), ws.dz_dq[i].leftCols(ri));
      motionSet::act<ADDTO>(S, ws.h[i], SD::middleCols(ws.dz_dqd[i], sp, ni));

      // H_qdq(own,:) = S^T (dz_dq - crf(v) dh_dq - icrf(h) dv_dq) ; dvq(:,own) = H_qdq(own,:)^T
      ws.tmpF.leftCols(ri) = ws.dz_dq[i].leftCols(ri);
      forceSet::motionAction<RMTO>(ws.v[i], ws.dh_dq[i].leftCols(ri), ws.tmpF.leftCols(ri));
      motionSet::act<RMTO>(ws.dv_dq[i].leftCols(si), ws.h[i], ws.tmpF.leftCols(si));
      internal::modSOSparseCols(ws.seg[i], iv, S, ws.tmpF, dvq_);

      // H_qdqd(own,:) = S^T (dz_dqd - icrf(h) dv_dqd)
      ws.tmpF.leftCols(ri) = ws.dz_dqd[i].leftCols(ri);
      motionSet::act<RMTO>(ws.dv_dqd[i].leftCols(si), ws.h[i], ws.tmpF.leftCols(si));
      internal::modSOSparseRows<false>(ws.seg[i], iv, S, ws.tmpF, dvv_);

      // H_qq(own,:) = -S^T (crf(vp) dz_dq + crf(ap) dh_dq + crf(wp) df_dq
      //                     + icrf(z) dv_dq_p + icrf(h) da_dq_p + icrf(f) dw_dq_p)
      forceSet::motionAction(ws.vp[i], ws.dz_dq[i].leftCols(ri), ws.tmpF.leftCols(ri));
      forceSet::motionAction<ADDTO>(ws.ap[i], ws.dh_dq[i].leftCols(ri), ws.tmpF.leftCols(ri));
      forceSet::motionAction<ADDTO>(ws.wp[i], ws.df_dq[i].leftCols(ri), ws.tmpF.leftCols(ri));
      motionSet::act<ADDTO>(ws.dv_dq[i].leftCols(si), ws.z[i], ws.tmpF.leftCols(si));
      motionSet::act<ADDTO>(ws.da_dq_p[i].leftCols(si), ws.h[i], ws.tmpF.leftCols(si));
      motionSet::act<ADDTO>(ws.dw_dq[i].leftCols(si), ws.f[i], ws.tmpF.leftCols(si));
      internal::modSOSparseRows<true>(ws.seg[i], iv, S, ws.tmpF, dqq_);

      // H_qa(own,:) = -S^T (icrf(h) dap_dqdd + crf(wp) df_dqdd), dap_dqdd = da_dqdd without the own columns
      forceSet::motionAction(ws.wp[i], ws.df_dqdd[i].leftCols(ri), ws.tmpF.leftCols(ri));
      if (sp > 0)
        motionSet::act<ADDTO>(ws.da_dqdd[i].leftCols(sp), ws.h[i], ws.tmpF.leftCols(sp));
      internal::modSOSparseRows<true>(ws.seg[i], iv, S, ws.tmpF, dqa_);

      if (p > 0)
      {
        ws.z[p] += liMi.act(ws.z[i]);
        ws.h[p] += liMi.act(ws.h[i]);
        ws.f[p] += liMi.act(ws.f[i]);
        // support columns [0, sp) -> the parent's support columns [0, sp); own + subtree columns [sp, ri)
        // -> the parent's descendant block starting at its compact column of the global column iv
        const Eigen::DenseIndex kip = model.joints[p].idx_v() + model.joints[p].nv();
        const Eigen::DenseIndex off = sp + (iv - kip), nd = ri - sp;
        std::vector<typename Workspace::Matrix6x> * frc[] = {&ws.dz_dq, &ws.dz_dqd, &ws.dh_dq, &ws.df_dq,
                                                             &ws.df_dqdd};
        for (std::vector<typename Workspace::Matrix6x> * m : frc)
        {
          if (off == sp) // the joint's columns follow the parent's own columns (always along a chain): one block
            forceSet::se3Action<ADDTO>(liMi, (*m)[i].leftCols(ri), (*m)[p].leftCols(ri));
          else
          {
            forceSet::se3Action<ADDTO>(liMi, (*m)[i].leftCols(sp), (*m)[p].leftCols(sp));
            forceSet::se3Action<ADDTO>(liMi, (*m)[i].middleCols(sp, nd), (*m)[p].middleCols(off, nd));
          }
        }

        // own columns from d(Xup^T)/dq_own: Xup^T icrf(z) S, Xup^T icrf(h) S, Xup^T icrf(f) S
        ColsBlock T = SD::middleCols(ws.tmpF, 0, ni);
        motionSet::act(S, ws.z[i], T);
        forceSet::se3Action<ADDTO>(liMi, T, SD::middleCols(ws.dz_dq[p], off, ni));
        motionSet::act(S, ws.h[i], T);
        forceSet::se3Action<ADDTO>(liMi, T, SD::middleCols(ws.dh_dq[p], off, ni));
        motionSet::act(S, ws.f[i], T);
        forceSet::se3Action<ADDTO>(liMi, T, SD::middleCols(ws.df_dq[p], off, ni));
      }
    }
  };

  ///
  /// \brief Branch-sparse forward-over-reverse second-order derivatives of lambda^T tau; same outputs and
  ///        conventions as computeModRNEASecondOrderDerivativesHandRolled (outputs zero-initialized by the
  ///        caller).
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
  inline void computeModRNEASecondOrderDerivativesHandRolledSparse(
    const ModelTpl<Scalar, Options, JointCollectionTpl> & model,
    DataTpl<Scalar, Options, JointCollectionTpl> & data,
    ModRNEASecondOrderHandRolledSparseWorkspaceTpl<Scalar, Options> & ws,
    const Eigen::MatrixBase<ConfigVectorType> & q,
    const Eigen::MatrixBase<TangentVectorType1> & v,
    const Eigen::MatrixBase<TangentVectorType2> & a,
    const Eigen::MatrixBase<TangentVectorType3> & lambda,
    const Eigen::MatrixBase<MatrixType1> & dqq,
    const Eigen::MatrixBase<MatrixType2> & dvv,
    const Eigen::MatrixBase<MatrixType3> & dvq,
    const Eigen::MatrixBase<MatrixType4> & dqa)
  {
    PINOCCHIO_CHECK_ARGUMENT_SIZE(q.size(), model.nq, "The joint configuration vector is not of right size");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(v.size(), model.nv, "The joint velocity vector is not of right size");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(a.size(), model.nv, "The joint acceleration vector is not of right size");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(lambda.size(), model.nv, "The input vector is not of right size");
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dqq.rows(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dqq.cols(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dvv.rows(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dvv.cols(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dvq.rows(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dvq.cols(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dqa.rows(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(dqa.cols(), model.nv);
    PINOCCHIO_CHECK_ARGUMENT_SIZE(ws.S.cols(), model.nv, "The workspace was not built for this model");
    assert(model.check(data) && "data is not consistent with model.");

    typedef typename ModelTpl<Scalar, Options, JointCollectionTpl>::JointIndex JointIndex;

    typedef ModRNEASecondOrderHandRolledSparseForwardStep<
      Scalar, Options, JointCollectionTpl, ConfigVectorType, TangentVectorType1, TangentVectorType2,
      TangentVectorType3>
      Pass1;
    for (JointIndex i = 1; i < (JointIndex)model.njoints; ++i)
    {
      Pass1::run(
        model.joints[i], data.joints[i],
        typename Pass1::ArgsType(model, data, ws, q.derived(), v.derived(), a.derived(), lambda.derived()));
    }

    typedef ModRNEASecondOrderHandRolledSparseBackwardStep<
      Scalar, Options, JointCollectionTpl, MatrixType1, MatrixType2, MatrixType3, MatrixType4>
      Pass2;
    for (JointIndex i = (JointIndex)(model.njoints - 1); i > 0; --i)
    {
      Pass2::run(
        model.joints[i],
        typename Pass2::ArgsType(
          model, data, ws, PINOCCHIO_EIGEN_CONST_CAST(MatrixType1, dqq),
          PINOCCHIO_EIGEN_CONST_CAST(MatrixType2, dvv), PINOCCHIO_EIGEN_CONST_CAST(MatrixType3, dvq),
          PINOCCHIO_EIGEN_CONST_CAST(MatrixType4, dqa)));
    }
  }

} // namespace pinocchio
