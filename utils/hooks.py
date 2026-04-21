import numpy as np
import torch

from SAE.unlearning_utils import get_percentile_threshold


class SAEReconstructHook:
    def __init__(
        self,
        sae,
    ):
        self.sae = sae

    @torch.no_grad()
    def __call__(self, module, input, output):
        output1, output2 = output[0].chunk(2)
        # reshape to SAE input shape
        output1 = output1.permute(0, 2, 3, 1).reshape(
            len(output1), output1.shape[-1] * output1.shape[-2], -1
        )
        output2 = output2.permute(0, 2, 3, 1).reshape(
            len(output2), output2.shape[-1] * output2.shape[-2], -1
        )
        output_cat = torch.cat([output1, output2], dim=0)
        sae_input, _, _ = self.sae.preprocess_input(output_cat)
        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)
        buf = top_acts.new_zeros(top_acts.shape[:-1] + (self.sae.W_dec.mT.shape[-1],))
        latents = buf.scatter_(dim=-1, index=top_indices, src=top_acts)
        sae_out = (latents @ self.sae.W_dec) + self.sae.b_dec
        sae_out1 = sae_out[: output1.shape[1] * len(output1)]
        sae_out2 = sae_out[output1.shape[1] * len(output1) :]
        hook_output = torch.cat(
            [
                sae_out1.reshape(
                    len(output1),
                    int(np.sqrt(output1.shape[-2])),
                    int(np.sqrt(output1.shape[-2])),
                    -1,
                ).permute(0, 3, 1, 2),
                sae_out2.reshape(
                    len(output2),
                    int(np.sqrt(output2.shape[-2])),
                    int(np.sqrt(output2.shape[-2])),
                    -1,
                ).permute(0, 3, 1, 2),
            ],
            dim=0,
        )

        return (hook_output,)


class SAEMaskedUnlearningHook:
    def __init__(
        self,
        concept_to_unlearn,
        percentile,
        multiplier,
        feature_importance_fn,
        concept_latents_dict,
        sae,
        steps=100,
        preserve_error=True,
        precomputed=None,  
    ):
        self.concept_to_unlearn = concept_to_unlearn
        self.percentile = percentile
        self.multiplier = multiplier
        self.feature_importance_fn = feature_importance_fn
        self.concept_latents_dict = concept_latents_dict
        self.sae = sae
        self.steps = steps
        self.preserve_error = preserve_error
        self.timestep_idx = 0

        if precomputed is None:
            precomputed = self._precompute_stats()

        self.top_feature_idxs = precomputed["top_feature_idxs"]
        self.scaling_factors = precomputed["scaling_factors"]
        self.all_concept_avg_acts = precomputed["all_concept_avg_acts"]

    def reset(self):
        self.timestep_idx = 0

    def _precompute_stats(self):
        top_feature_idxs = []
        scaling_factors = []
        all_concept_avg_acts = []

        for timestep in range(self.steps):
            timestep_feature_idxs = []
            timestep_scaling_factors = []
            timestep_all_concept_avg_acts = []

            for concept in self.concept_to_unlearn:
                feature_scores = self.feature_importance_fn(
                    self.concept_latents_dict, concept, timestep
                ).float()

                percentile_threshold = get_percentile_threshold(
                    feature_scores, self.percentile
                )
                cur_top_feature_idxs = torch.where(
                    feature_scores > percentile_threshold
                )[0]

                timestep_feature_idxs.append(cur_top_feature_idxs)

                concept_acts = self.concept_latents_dict[concept][
                    :, timestep, cur_top_feature_idxs
                ]
                avg_acts = concept_acts.mean(0)
                cur_scaling_factors = avg_acts * self.multiplier
                timestep_scaling_factors.append(cur_scaling_factors)

                cur_all_concept_avg_acts = torch.zeros(
                    (len(cur_top_feature_idxs)),
                    dtype=avg_acts.dtype,
                )
                for other_concept in self.concept_latents_dict:
                    cur_all_concept_avg_acts += self.concept_latents_dict[other_concept][
                        :, timestep, cur_top_feature_idxs
                    ].mean(dim=0)
                cur_all_concept_avg_acts /= len(self.concept_latents_dict)
                timestep_all_concept_avg_acts.append(cur_all_concept_avg_acts)

            top_feature_idxs.append(torch.cat(timestep_feature_idxs))
            scaling_factors.append(torch.cat(timestep_scaling_factors))
            all_concept_avg_acts.append(torch.cat(timestep_all_concept_avg_acts))

        return {
            "top_feature_idxs": top_feature_idxs,
            "scaling_factors": scaling_factors,
            "all_concept_avg_acts": all_concept_avg_acts,
        }

    @torch.no_grad()
    def __call__(self, module, input, output):
        output1, output2 = output[0].chunk(2)

        output1 = output1.permute(0, 2, 3, 1).reshape(
            len(output1), output1.shape[-1] * output1.shape[-2], -1
        )
        output2 = output2.permute(0, 2, 3, 1).reshape(
            len(output2), output2.shape[-1] * output2.shape[-2], -1
        )
        h, w = int(np.sqrt(output2.shape[-2])), int(np.sqrt(output2.shape[-2]))
        output_cat = torch.cat([output1, output2], dim=0)

        sae_input, _, _ = self.sae.preprocess_input(output_cat)
        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)
        buf = top_acts.new_zeros(top_acts.shape[:-1] + (self.sae.W_dec.mT.shape[-1],))
        latents = buf.scatter_(dim=-1, index=top_indices, src=top_acts)
        recon_acts_original = (latents @ self.sae.W_dec) + self.sae.b_dec
        latents = latents.reshape(len(output_cat), -1, self.sae.num_latents)
        recon_acts_original = recon_acts_original.reshape(len(output_cat), -1, self.sae.d_in)

        if self.preserve_error:
            error_original = (recon_acts_original - output_cat).float()

        cur_top_feature_idxs = self.top_feature_idxs[self.timestep_idx].to(pre_acts.device)
        cur_all_concept_avg_acts = self.all_concept_avg_acts[self.timestep_idx].to(pre_acts.device)
        cur_scaling = self.scaling_factors[self.timestep_idx].to(pre_acts.device)

        mask = latents[:, :, cur_top_feature_idxs] > cur_all_concept_avg_acts

        cur_scaling = cur_scaling.view(1, 1, -1).expand(mask.size(0), mask.size(1), -1)

        selected_latents = latents[:, :, cur_top_feature_idxs]
        selected_latents = torch.where(
            mask, selected_latents * cur_scaling, selected_latents
        )
        latents[:, :, cur_top_feature_idxs] = selected_latents

        recon_acts_ablated = (latents @ self.sae.W_dec) + self.sae.b_dec
        if self.preserve_error:
            recon_acts_ablated = (recon_acts_ablated + error_original).to(output2.dtype)
        else:
            recon_acts_ablated = recon_acts_ablated.to(output_cat.dtype)

        hook_output = recon_acts_ablated.reshape(
            len(output_cat), h, w, -1
        ).permute(0, 3, 1, 2)

        self.timestep_idx += 1
        return (hook_output,)


class SAEFeatureInterventionHook:
    def __init__(
        self,
        sae,
        feature_idx,
        multiplier,
    ):
        """Simple hook that multiplies specific SAE feature activations by a scalar.

        Args:
            sae: The trained SAE model
            feature_idx: Index of the feature to modify
            multiplier: Factor to multiply the feature activation by
        """
        self.sae = sae
        self.feature_idx = feature_idx
        self.multiplier = multiplier

    @torch.no_grad()
    def __call__(self, module, input, output):
        output1, output2 = output[0].chunk(2)
        # reshape to SAE input shape
        output1 = output1.permute(0, 2, 3, 1).reshape(
            len(output1), output1.shape[-1] * output1.shape[-2], -1
        )
        output2 = output2.permute(0, 2, 3, 1).reshape(
            len(output2), output2.shape[-1] * output2.shape[-2], -1
        )
        output_cat = torch.cat([output1, output2], dim=0)

        # Encode activations
        sae_input, _, _ = self.sae.preprocess_input(output_cat)
        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)
        buf = top_acts.new_zeros(top_acts.shape[:-1] + (self.sae.W_dec.mT.shape[-1],))
        latents = buf.scatter_(dim=-1, index=top_indices, src=top_acts)

        # Modify specified feature activation
        latents[..., self.feature_idx] *= self.multiplier

        # Decode modified activations
        sae_out = (latents @ self.sae.W_dec) + self.sae.b_dec

        # Reshape back to original format
        h = w = int(np.sqrt(output2.shape[-2]))
        hook_output = sae_out.reshape(
            len(output_cat),
            h,
            w,
            -1,
        ).permute(0, 3, 1, 2)

        return (hook_output,)

class SAEFeatureHeatmapHook:
    def __init__(
        self,
        concept_to_unlearn,
        percentile,
        feature_importance_fn,
        concept_latents_dict,
        sae,
        steps=100,
        capture_timesteps=(47, 30, 10, 1),
        precomputed=None,
    ):
        self.concept_to_unlearn = concept_to_unlearn
        self.percentile = percentile
        self.feature_importance_fn = feature_importance_fn
        self.concept_latents_dict = concept_latents_dict
        self.sae = sae
        self.steps = steps
        self.capture_timesteps = set(capture_timesteps)

        self.timestep_idx = 0
        self.captured = {}

        if precomputed is None:
            precomputed = self._precompute_stats()

        self.top_feature_idxs = precomputed["top_feature_idxs"]
        self.top_feature_scores = precomputed["top_feature_scores"]
        self.all_concept_avg_acts = precomputed["all_concept_avg_acts"]

    def reset(self):
        self.timestep_idx = 0
        self.captured = {}

    def _precompute_stats(self):
        top_feature_idxs = []
        top_feature_scores = []
        all_concept_avg_acts = []

        for timestep in range(self.steps):
            timestep_feature_idxs = []
            timestep_feature_scores = []
            timestep_all_concept_avg_acts = []

            for concept in self.concept_to_unlearn:
                feature_scores = self.feature_importance_fn(
                    self.concept_latents_dict, concept, timestep
                ).float()

                percentile_threshold = get_percentile_threshold(
                    feature_scores, self.percentile
                )
                cur_top_feature_idxs = torch.where(
                    feature_scores > percentile_threshold
                )[0]

                cur_top_feature_scores = feature_scores[cur_top_feature_idxs]

                cur_all_concept_avg_acts = torch.zeros(
                    (len(cur_top_feature_idxs),),
                    dtype=feature_scores.dtype,
                )
                for other_concept in self.concept_latents_dict:
                    cur_all_concept_avg_acts += self.concept_latents_dict[other_concept][
                        :, timestep, cur_top_feature_idxs
                    ].mean(dim=0)
                cur_all_concept_avg_acts /= len(self.concept_latents_dict)

                # 按 score 从大到小排序
                sort_idx = torch.argsort(cur_top_feature_scores, descending=True)
                cur_top_feature_idxs = cur_top_feature_idxs[sort_idx]
                cur_top_feature_scores = cur_top_feature_scores[sort_idx]
                cur_all_concept_avg_acts = cur_all_concept_avg_acts[sort_idx]

                timestep_feature_idxs.append(cur_top_feature_idxs)
                timestep_feature_scores.append(cur_top_feature_scores)
                timestep_all_concept_avg_acts.append(cur_all_concept_avg_acts)


            top_feature_idxs.append(torch.cat(timestep_feature_idxs))
            top_feature_scores.append(torch.cat(timestep_feature_scores))
            all_concept_avg_acts.append(torch.cat(timestep_all_concept_avg_acts))


        return {
            "top_feature_idxs": top_feature_idxs,
            "top_feature_scores": top_feature_scores,
            "all_concept_avg_acts": all_concept_avg_acts,
        }

    @torch.no_grad()
    def __call__(self, module, input, output):
        x = output[0]                      # [2B, C, H, W]
        output1, output2 = x.chunk(2)     # CFG: unconditional / conditional
        bsz, channels, h, w = output2.shape

        # 和原实现一致，变成 [B, HW, C]
        output1 = output1.permute(0, 2, 3, 1).reshape(bsz, h * w, channels)
        output2 = output2.permute(0, 2, 3, 1).reshape(bsz, h * w, channels)
        output_cat = torch.cat([output1, output2], dim=0)  # [2B, HW, C]

        sae_input, _, _ = self.sae.preprocess_input(output_cat)
        pre_acts = self.sae.pre_acts(sae_input)
        top_acts, top_indices = self.sae.select_topk(pre_acts)
        buf = top_acts.new_zeros(top_acts.shape[:-1] + (self.sae.W_dec.mT.shape[-1],))
        latents = buf.scatter_(dim=-1, index=top_indices, src=top_acts)
        recon_acts_original = (latents @ self.sae.W_dec) + self.sae.b_dec
        latents = latents.reshape(len(output_cat), -1, self.sae.num_latents)  # [2B, HW, F]
        recon_acts_original = recon_acts_original.reshape(len(output_cat), -1, self.sae.d_in)

        if self.timestep_idx in self.capture_timesteps:
            cur_top_feature_idxs = self.top_feature_idxs[self.timestep_idx].to(latents.device)
            cur_all_concept_avg_acts = self.all_concept_avg_acts[self.timestep_idx].to(latents.device)
            cur_top_feature_scores = self.top_feature_scores[self.timestep_idx].to(latents.device)
            
            latents_cond = latents[bsz:] # just conditional part, shape [B, HW, F]
            selected_maps = latents_cond[:, :, cur_top_feature_idxs]  # [B, HW, K]
            mask = selected_maps > cur_all_concept_avg_acts.view(1, 1, -1)
            selected_maps = torch.where(mask,selected_maps,torch.zeros_like(selected_maps),)
            selected_maps = selected_maps.reshape(bsz, h, w, -1).permute(0, 3, 1, 2)
            selected_maps = selected_maps.detach().float().cpu()
            
            score_max = cur_top_feature_scores.max()
            cur_top_feature_scores_norm = cur_top_feature_scores / score_max

            self.captured[self.timestep_idx] = {
                "feature_ids": cur_top_feature_idxs.detach().cpu().tolist(),
                "feature_scores": cur_top_feature_scores.detach().float().cpu().tolist(),
                "feature_scores_norm": cur_top_feature_scores_norm.detach().float().cpu().tolist(),
                "maps": selected_maps,
            }

        self.timestep_idx += 1

        return output
