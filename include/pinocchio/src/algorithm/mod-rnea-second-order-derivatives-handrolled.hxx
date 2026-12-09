//
// Copyright (c) 2026 INRIA
//

#pragma once

// IWYU pragma: private, include "pinocchio/algorithm/mod-rnea-second-order-derivatives-handrolled.hpp"

#ifdef PINOCCHIO_LSP
  #undef PINOCCHIO_LSP
  #include "pinocchio/algorithm/mod-rnea-second-order-derivatives-handrolled.hpp"
#endif // PINOCCHIO_LSP

#include "pinocchio/multibody/visitor.hpp"
#include "pinocchio/algorithm/check.hpp"

// Notation follows modID_second_derivatives.m:
//   crm(x) M  -> motionSet::motionAction(x, M)      (x  x  M_j)
//   crf(x) F  -> forceSet::motionAction(x, F)       (x  x* F_j)
//   icrf(f) M -> motionSet::act(M, f)               (M_j x* f)
//   I M       -> motionSet::inertiaAction(I, M)
//   Xup M     -> motionSet::se3ActionInverse(liMi, M)
//   Xup^T F   -> forceSet::se3Action(liMi, F)
// For joint i: support columns are [0, ki), support + subtree columns are [0, kb).

namespace pinocchio
{
  namespace internal
  {
    // Xup * parent tangent on the parent's support columns, zero up to this joint's own columns.
    template<typename SE3Type, typename Matrix6x>
    inline void modSOHandRolledPropagate(
      const SE3Type & liMi,
      const Matrix6x & parent,
      Matrix6x & child,
      const Eigen::DenseIndex kp,
      const Eigen::DenseIndex iv)
    {
      if (kp > 0)
        motionSet::se3ActionInverse(liMi, parent.leftCols(kp), child.leftCols(kp));
      if (iv > kp)
        child.middleCols(kp, iv - kp).setZero();
    }
  } // namespace internal

  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename ConfigVectorType,
    typename TangentVectorType1,
    typename TangentVectorType2,
    typename TangentVectorType3>
  struct ModRNEASecondOrderHandRolledForwardStep
  : public fusion::JointUnaryVisitorBase<ModRNEASecondOrderHandRolledForwardStep<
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
    typedef ModRNEASecondOrderHandRolledWorkspaceTpl<Scalar, Options> Workspace;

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
      typedef typename SizeDepType<JointModel::NV>::template ColsReturn<
        typename Workspace::Matrix6x>::Type ColsBlock;

      const JointIndex i = jmodel.id();
      const JointIndex p = model.parents[i];
      const Eigen::DenseIndex iv = jmodel.idx_v();
      const Eigen::DenseIndex ki = iv + jmodel.nv();
      const Eigen::DenseIndex kb = iv + data.nvSubtree[i];
      const Eigen::DenseIndex kp =
        (p > 0) ? (Eigen::DenseIndex)(model.joints[p].idx_v() + model.joints[p].nv()) : 0;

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

      // ---- forward-mode tangents (motion type), valid on [0, ki) ----
      // dv_dq (= dv_dq_p): Xup*dv_dq{parent}, own cols crm(vp) S
      internal::modSOHandRolledPropagate(liMi, ws.dv_dq[p], ws.dv_dq[i], kp, iv);
      motionSet::motionAction(ws.vp[i], S, jmodel.jointCols(ws.dv_dq[i]));
      // dw_dq (= dw_dq_p): own cols crm(wp) S
      internal::modSOHandRolledPropagate(liMi, ws.dw_dq[p], ws.dw_dq[i], kp, iv);
      motionSet::motionAction(ws.wp[i], S, jmodel.jointCols(ws.dw_dq[i]));
      // da_dq_p: Xup*da_dq{parent}, own cols crm(ap) S
      internal::modSOHandRolledPropagate(liMi, ws.da_dq[p], ws.da_dq_p[i], kp, iv);
      motionSet::motionAction(ws.ap[i], S, jmodel.jointCols(ws.da_dq_p[i]));
      // da_dq = da_dq_p - crm(vJ) dv_dq
      ws.da_dq[i].leftCols(ki) = ws.da_dq_p[i].leftCols(ki);
      motionSet::motionAction<RMTO>(ws.vJ[i], ws.dv_dq[i].leftCols(ki), ws.da_dq[i].leftCols(ki));
      // dv_dqd: Xup*dv_dqd{parent}, own cols S
      internal::modSOHandRolledPropagate(liMi, ws.dv_dqd[p], ws.dv_dqd[i], kp, iv);
      jmodel.jointCols(ws.dv_dqd[i]) = S;
      // da_dqdd: Xup*da_dqdd{parent}, own cols S
      internal::modSOHandRolledPropagate(liMi, ws.da_dqdd[p], ws.da_dqdd[i], kp, iv);
      jmodel.jointCols(ws.da_dqdd[i]) = S;

      // ---- body forces ----
      const Inertia & I = model.inertias[i];
      const Force Iv = I * ws.v[i];
      ws.h[i] = I * ws.w[i];                                             // h = I w
      ws.z[i] = I * ws.w[i].cross(ws.v[i]) - ws.w[i].cross(Iv);          // z = I crm(w) v - crf(w) I v
      ws.f[i] = I * ws.a[i] + ws.v[i].cross(Iv);                         // f = I a + crf(v) I v

      // ---- force-type tangents, valid on [0, ki); [ki, kb) is filled by children ----
      // dh_dq = I dw_dq
      motionSet::inertiaAction(I, ws.dw_dq[i].leftCols(ki), ws.dh_dq[i].leftCols(ki));
      // tmpF = I dv_dq (used twice below)
      motionSet::inertiaAction(I, ws.dv_dq[i].leftCols(ki), ws.tmpF.leftCols(ki));
      // dz_dq = I crm(w) dv_dq - I crm(v) dw_dq - crf(w) I dv_dq - icrf(I v) dw_dq
      motionSet::motionAction(ws.w[i], ws.dv_dq[i].leftCols(ki), ws.tmpM.leftCols(ki));
      motionSet::motionAction<RMTO>(ws.v[i], ws.dw_dq[i].leftCols(ki), ws.tmpM.leftCols(ki));
      motionSet::inertiaAction(I, ws.tmpM.leftCols(ki), ws.dz_dq[i].leftCols(ki));
      forceSet::motionAction<RMTO>(ws.w[i], ws.tmpF.leftCols(ki), ws.dz_dq[i].leftCols(ki));
      motionSet::act<RMTO>(ws.dw_dq[i].leftCols(ki), Iv, ws.dz_dq[i].leftCols(ki));
      // df_dq = I da_dq + crf(v) I dv_dq + icrf(I v) dv_dq
      motionSet::inertiaAction(I, ws.da_dq[i].leftCols(ki), ws.df_dq[i].leftCols(ki));
      forceSet::motionAction<ADDTO>(ws.v[i], ws.tmpF.leftCols(ki), ws.df_dq[i].leftCols(ki));
      motionSet::act<ADDTO>(ws.dv_dq[i].leftCols(ki), Iv, ws.df_dq[i].leftCols(ki));
      // dz_dqd = I crm(w) dv_dqd - crf(w) I dv_dqd
      motionSet::motionAction(ws.w[i], ws.dv_dqd[i].leftCols(ki), ws.tmpM.leftCols(ki));
      motionSet::inertiaAction(I, ws.tmpM.leftCols(ki), ws.dz_dqd[i].leftCols(ki));
      motionSet::inertiaAction(I, ws.dv_dqd[i].leftCols(ki), ws.tmpF.leftCols(ki));
      forceSet::motionAction<RMTO>(ws.w[i], ws.tmpF.leftCols(ki), ws.dz_dqd[i].leftCols(ki));
      // df_dqdd = I da_dqdd
      motionSet::inertiaAction(I, ws.da_dqdd[i].leftCols(ki), ws.df_dqdd[i].leftCols(ki));

      if (kb > ki)
      {
        ws.dh_dq[i].middleCols(ki, kb - ki).setZero();
        ws.dz_dq[i].middleCols(ki, kb - ki).setZero();
        ws.df_dq[i].middleCols(ki, kb - ki).setZero();
        ws.dz_dqd[i].middleCols(ki, kb - ki).setZero();
        ws.df_dqdd[i].middleCols(ki, kb - ki).setZero();
      }
    }
  };

  template<
    typename Scalar,
    int Options,
    template<typename, int> class JointCollectionTpl,
    typename MatrixType1,
    typename MatrixType2,
    typename MatrixType3,
    typename MatrixType4>
  struct ModRNEASecondOrderHandRolledBackwardStep
  : public fusion::JointUnaryVisitorBase<ModRNEASecondOrderHandRolledBackwardStep<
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
    typedef ModRNEASecondOrderHandRolledWorkspaceTpl<Scalar, Options> Workspace;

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
      typedef typename SizeDepType<JointModel::NV>::template ColsReturn<
        typename Workspace::Matrix6x>::Type ColsBlock;

      MatrixType1 & dqq_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType1, dqq);
      MatrixType2 & dvv_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType2, dvv);
      MatrixType3 & dvq_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType3, dvq);
      MatrixType4 & dqa_ = PINOCCHIO_EIGEN_CONST_CAST(MatrixType4, dqa);

      const JointIndex i = jmodel.id();
      const JointIndex p = model.parents[i];
      const Eigen::DenseIndex iv = jmodel.idx_v();
      const Eigen::DenseIndex ni = jmodel.nv();
      const Eigen::DenseIndex ki = iv + ni;
      const Eigen::DenseIndex kb = iv + data.nvSubtree[i];
      const SE3 & liMi = data.liMi[i];

      ColsBlock S = jmodel.jointCols(ws.S);

      // z = z + crf(vJ) h ; dz_dq = dz_dq + crf(vJ) dh_dq ; dz_dqd(:,ii) += icrf(h) S
      ws.z[i] += ws.vJ[i].cross(ws.h[i]);
      forceSet::motionAction<ADDTO>(ws.vJ[i], ws.dh_dq[i].leftCols(kb), ws.dz_dq[i].leftCols(kb));
      motionSet::act<ADDTO>(S, ws.h[i], jmodel.jointCols(ws.dz_dqd[i]));

      // H_qdq(ii,:) = S^T (dz_dq - crf(v) dh_dq - icrf(h) dv_dq) ; dvq(:,ii) = H_qdq(ii,:)^T
      ws.tmpF.leftCols(kb) = ws.dz_dq[i].leftCols(kb);
      forceSet::motionAction<RMTO>(ws.v[i], ws.dh_dq[i].leftCols(kb), ws.tmpF.leftCols(kb));
      motionSet::act<RMTO>(ws.dv_dq[i].leftCols(ki), ws.h[i], ws.tmpF.leftCols(ki));
      dvq_.block(0, iv, kb, ni).noalias() = ws.tmpF.leftCols(kb).transpose() * S;

      // H_qdqd(ii,:) = S^T (dz_dqd - icrf(h) dv_dqd)
      ws.tmpF.leftCols(kb) = ws.dz_dqd[i].leftCols(kb);
      motionSet::act<RMTO>(ws.dv_dqd[i].leftCols(ki), ws.h[i], ws.tmpF.leftCols(ki));
      dvv_.block(iv, 0, ni, kb).noalias() = S.transpose() * ws.tmpF.leftCols(kb);

      // H_qq(ii,:) = -S^T (crf(vp) dz_dq + crf(ap) dh_dq + crf(wp) df_dq
      //                    + icrf(z) dv_dq_p + icrf(h) da_dq_p + icrf(f) dw_dq_p)
      forceSet::motionAction(ws.vp[i], ws.dz_dq[i].leftCols(kb), ws.tmpF.leftCols(kb));
      forceSet::motionAction<ADDTO>(ws.ap[i], ws.dh_dq[i].leftCols(kb), ws.tmpF.leftCols(kb));
      forceSet::motionAction<ADDTO>(ws.wp[i], ws.df_dq[i].leftCols(kb), ws.tmpF.leftCols(kb));
      motionSet::act<ADDTO>(ws.dv_dq[i].leftCols(ki), ws.z[i], ws.tmpF.leftCols(ki));
      motionSet::act<ADDTO>(ws.da_dq_p[i].leftCols(ki), ws.h[i], ws.tmpF.leftCols(ki));
      motionSet::act<ADDTO>(ws.dw_dq[i].leftCols(ki), ws.f[i], ws.tmpF.leftCols(ki));
      dqq_.block(iv, 0, ni, kb).noalias() = -S.transpose() * ws.tmpF.leftCols(kb);

      // H_qa(ii,:) = -S^T (icrf(h) dap_dqdd + crf(wp) df_dqdd), dap_dqdd = da_dqdd without own cols
      forceSet::motionAction(ws.wp[i], ws.df_dqdd[i].leftCols(kb), ws.tmpF.leftCols(kb));
      if (iv > 0)
        motionSet::act<ADDTO>(ws.da_dqdd[i].leftCols(iv), ws.h[i], ws.tmpF.leftCols(iv));
      dqa_.block(iv, 0, ni, kb).noalias() = -S.transpose() * ws.tmpF.leftCols(kb);

      if (p > 0)
      {
        ws.z[p] += liMi.act(ws.z[i]);
        ws.h[p] += liMi.act(ws.h[i]);
        ws.f[p] += liMi.act(ws.f[i]);
        forceSet::se3Action<ADDTO>(liMi, ws.dz_dq[i].leftCols(kb), ws.dz_dq[p].leftCols(kb));
        forceSet::se3Action<ADDTO>(liMi, ws.dz_dqd[i].leftCols(kb), ws.dz_dqd[p].leftCols(kb));
        forceSet::se3Action<ADDTO>(liMi, ws.dh_dq[i].leftCols(kb), ws.dh_dq[p].leftCols(kb));
        forceSet::se3Action<ADDTO>(liMi, ws.df_dq[i].leftCols(kb), ws.df_dq[p].leftCols(kb));
        forceSet::se3Action<ADDTO>(liMi, ws.df_dqdd[i].leftCols(kb), ws.df_dqdd[p].leftCols(kb));

        // own columns from d(Xup^T)/dq_ii: Xup^T icrf(z) S, Xup^T icrf(h) S, Xup^T icrf(f) S
        ColsBlock T = jmodel.jointCols(ws.tmpF);
        motionSet::act(S, ws.z[i], T);
        forceSet::se3Action<ADDTO>(liMi, T, jmodel.jointCols(ws.dz_dq[p]));
        motionSet::act(S, ws.h[i], T);
        forceSet::se3Action<ADDTO>(liMi, T, jmodel.jointCols(ws.dh_dq[p]));
        motionSet::act(S, ws.f[i], T);
        forceSet::se3Action<ADDTO>(liMi, T, jmodel.jointCols(ws.df_dq[p]));
      }
    }
  };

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

    typedef ModRNEASecondOrderHandRolledForwardStep<
      Scalar, Options, JointCollectionTpl, ConfigVectorType, TangentVectorType1,
      TangentVectorType2, TangentVectorType3>
      Pass1;
    for (JointIndex i = 1; i < (JointIndex)model.njoints; ++i)
    {
      Pass1::run(
        model.joints[i], data.joints[i],
        typename Pass1::ArgsType(
          model, data, ws, q.derived(), v.derived(), a.derived(), lambda.derived()));
    }

    typedef ModRNEASecondOrderHandRolledBackwardStep<
      Scalar, Options, JointCollectionTpl, MatrixType1, MatrixType2, MatrixType3, MatrixType4>
      Pass2;
    for (JointIndex i = (JointIndex)(model.njoints - 1); i > 0; --i)
    {
      Pass2::run(
        model.joints[i],
        typename Pass2::ArgsType(
          model, data, ws, PINOCCHIO_EIGEN_CONST_CAST(MatrixType1, dqq),
          PINOCCHIO_EIGEN_CONST_CAST(MatrixType2, dvv),
          PINOCCHIO_EIGEN_CONST_CAST(MatrixType3, dvq),
          PINOCCHIO_EIGEN_CONST_CAST(MatrixType4, dqa)));
    }
  }

} // namespace pinocchio
