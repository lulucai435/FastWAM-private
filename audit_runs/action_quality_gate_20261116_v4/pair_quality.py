"""One scalar candidate-quality function trained by absolute and paired losses.

Pair normalization is fitted from discordant training candidates only. It
rescales the auxiliary training logit difference, never the deployed sigmoid.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

VARIANTS=('raw_pair','rms_pair')
L2=.1
EPS=1e-12


def scene_weights(groups):
    groups=np.asarray(groups)
    weights=np.array([1./np.count_nonzero(groups==g) for g in groups])
    return weights/weights.sum()


class PairedKernelLogistic:
    def fit(self,gram,labels,groups,pairs,variant='rms_pair',pair_weight=1.):
        gram=np.asarray(gram,dtype=np.float64)
        labels=np.asarray(labels,dtype=float);groups=np.asarray(groups)
        if variant not in VARIANTS or pair_weight<0:
            raise ValueError('Invalid paired-loss setting')
        if gram.shape!=(len(labels),len(labels)) or not np.isfinite(gram).all():
            raise ValueError('Invalid training Gram')
        if len(groups)!=len(labels) or not len(labels) or not np.isin(labels,[0,1]).all():
            raise ValueError('Invalid candidate labels/groups')
        pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
        if pairs.size and (pairs.min()<0 or pairs.max()>=len(labels)):
            raise ValueError('Pair indices outside training candidates')
        if len(pairs):
            lo,hi=pairs.T
            if np.any(groups[lo]!=groups[hi]) or np.any(labels[lo]==labels[hi]):
                raise ValueError('Paired loss requires same-scene discordant outcomes')
        self.labels=labels;self.weights=scene_weights(groups)
        eigenvalues,vectors=np.linalg.eigh((gram+gram.T)/2.)
        tolerance=max(EPS,max(0.,float(eigenvalues.max()))*1e-10)
        if eigenvalues.min() < -max(1e-8,tolerance*100):
            raise ValueError('Kernel not positive semidefinite')
        keep=eigenvalues>tolerance
        self.projection=vectors[:,keep]/np.sqrt(eigenvalues[keep])[None,:]
        raw_design=gram@self.projection
        self.design=np.column_stack((np.ones(len(raw_design)),raw_design))
        self.penalized=np.r_[0.,np.ones(raw_design.shape[1])]
        self.raw_pair_design=self.design[pairs[:,1]]-self.design[pairs[:,0]]
        if len(pairs):
            assert np.array_equal(self.raw_pair_design[:,0],np.zeros(len(pairs)))
            self.pair_labels=labels[pairs[:,1]]
            self.pair_weights=scene_weights(groups[pairs[:,0]])
            norms2=np.sum(self.raw_pair_design[:,1:]**2,axis=1)
            rms=float(np.sqrt(self.pair_weights@norms2))
        else:
            self.pair_labels=np.empty(0);self.pair_weights=np.empty(0)
            norms2=np.empty(0);rms=0.
        self.pair_scale=rms if variant=='rms_pair' and rms>EPS else 1.
        self.pair_design=self.raw_pair_design/self.pair_scale
        # Zero represented contrast cannot supply an informative gradient.
        # Preserve zero members' constant loss when another pair is informative.
        self.effective_pair_weight=float(pair_weight) if len(pairs) and rms>EPS else 0.
        self.initial=np.zeros(self.design.shape[1])
        prior=np.clip(self.weights@labels,1e-6,1-1e-6)
        self.initial[0]=np.log(prior/(1-prior))
        initial_parts=self.components(self.initial)
        fit=minimize(self.objective,self.initial,method='L-BFGS-B',jac=True,
                     options=dict(maxiter=500,ftol=1e-12,gtol=1e-8,maxls=50))
        self.beta=fit.x
        gradient=float(np.max(np.abs(self.objective(self.beta)[1])))
        if not fit.success and gradient>1e-5:
            raise RuntimeError(('Paired quality fit failed',str(fit.message),gradient))
        final=self.components(self.beta)
        raw_margin=self.raw_pair_design@self.beta
        normalized_margin=self.pair_design@self.beta
        bce_norm=float(np.linalg.norm(initial_parts['bce_gradient'][1:]))
        raw_norm=float(np.linalg.norm(initial_parts['raw_pair_gradient'][1:]))
        effective_norm=float(np.linalg.norm(initial_parts['effective_pair_gradient'][1:]))
        self.fit_info=dict(success=bool(fit.success),iterations=int(fit.nit),gradient_inf=gradient,
            training_rows=len(labels),gram_rank=int(keep.sum()),
            gram_rank_rule='same v3 numerical PSD tolerance, no added rank cutoff',
            intercept=True,l2=L2,scene_equal_success_prevalence=float(self.weights@labels),
            class_balanced=False,variant=variant,pair_weight_requested=float(pair_weight),
            pair_weight_effective=self.effective_pair_weight,training_pairs=len(pairs),
            pair_scene_groups=len(np.unique(groups[pairs[:,0]])) if len(pairs) else 0,
            zero_represented_pairs=int(np.count_nonzero(norms2<=EPS**2)),
            pair_feature_rms=rms,pair_logit_scale=self.pair_scale,
            normalization='one scene-weighted RMS of represented training-pair feature differences; intercept excluded',
            fallback='BCE only: no nonzero discordant training contrast' if self.effective_pair_weight==0 and pair_weight>0 else None,
            initial_gradient_norms=dict(bce_nonintercept=bce_norm,raw_pair_nonintercept=raw_norm,
                effective_pair_nonintercept=effective_norm,
                raw_pair_over_bce=raw_norm/bce_norm if bce_norm>EPS else None,
                effective_pair_over_bce=effective_norm/bce_norm if bce_norm>EPS else None),
            final_losses={k:float(final[k]) for k in ('bce_loss','pair_loss','weighted_pair_loss','l2_loss','total_loss')},
            training_pair_margins=dict(raw_median_abs=float(np.median(np.abs(raw_margin))) if len(pairs) else None,
                normalized_median_abs=float(np.median(np.abs(normalized_margin))) if len(pairs) else None,
                raw_mean_oriented=float(np.mean((2*self.pair_labels-1)*raw_margin)) if len(pairs) else None,
                normalized_mean_oriented=float(np.mean((2*self.pair_labels-1)*normalized_margin)) if len(pairs) else None),
            prediction='sigmoid(original single-candidate logit); no inference-time pair normalization')
        return self

    def components(self,beta):
        eta=self.design@beta
        bce_loss=float(self.weights@(np.logaddexp(0.,eta)-self.labels*eta))
        bce_gradient=self.design.T@(self.weights*(expit(eta)-self.labels))
        pair_eta=self.pair_design@beta
        raw_eta=self.raw_pair_design@beta
        if len(self.pair_labels):
            pair_loss=float(self.pair_weights@(np.logaddexp(0.,pair_eta)-self.pair_labels*pair_eta))
            pair_gradient=self.pair_design.T@(self.pair_weights*(expit(pair_eta)-self.pair_labels))
            raw_pair_gradient=self.raw_pair_design.T@(self.pair_weights*(expit(raw_eta)-self.pair_labels))
        else:
            pair_loss=0.;pair_gradient=np.zeros_like(beta);raw_pair_gradient=np.zeros_like(beta)
        l2_loss=.5*L2*float(np.sum(self.penalized*beta**2))
        l2_gradient=L2*self.penalized*beta
        effective=self.effective_pair_weight*pair_gradient
        return dict(bce_loss=bce_loss,pair_loss=pair_loss,
            weighted_pair_loss=self.effective_pair_weight*pair_loss,l2_loss=l2_loss,
            total_loss=bce_loss+self.effective_pair_weight*pair_loss+l2_loss,
            bce_gradient=bce_gradient,raw_pair_gradient=raw_pair_gradient,
            effective_pair_gradient=effective,l2_gradient=l2_gradient,
            total_gradient=bce_gradient+effective+l2_gradient)

    def objective(self,beta):
        parts=self.components(beta)
        return parts['total_loss'],parts['total_gradient']

    def predict_logit(self,gram):
        design=np.asarray(gram,dtype=np.float64)@self.projection
        return np.column_stack((np.ones(len(design)),design))@self.beta

    def predict(self,gram):
        return expit(self.predict_logit(gram))
