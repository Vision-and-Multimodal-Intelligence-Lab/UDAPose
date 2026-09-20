"""Evaluation settings shared by ExLPose, CrowdPose, and EHPT."""

import contextlib
import copy
import io

import numpy as np
from xtcocotools.cocoeval import COCOeval


CROWDPOSE_SIGMAS = np.array(
    [.79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89, .79, .79]
) / 10.0


class PoseCOCOeval(COCOeval):
    def __init__(self, cocoGt=None, cocoDt=None, iouType="keypoints"):
        # These 14-joint datasets use bbox width * height * 0.53 for GT area.
        super().__init__(cocoGt, cocoDt, iouType, sigmas=CROWDPOSE_SIGMAS.copy(), use_area=False)

    def get_type_result(self, first=0.2, second=0.8):
        """Summarize crowd groups from the per-image results gathered across ranks."""
        params = self._paramsEval
        image_ids = params.imgIds
        num_categories = len(params.catIds) if params.useCats else 1
        eval_imgs = np.asarray(self.evalImgs, dtype=object).reshape(
            num_categories, len(params.areaRng), len(image_ids)
        )
        crowd_indices = [self.cocoGt.imgs[image_id]["crowdIndex"] for image_id in image_ids]
        groups = [
            [i for i, value in enumerate(crowd_indices) if value < first],
            [i for i, value in enumerate(crowd_indices) if first <= value < second],
            [i for i, value in enumerate(crowd_indices) if value >= second],
        ]
        results = []
        for indices in groups:
            if not indices:
                results.append(-1.0)
                continue
            group_eval = COCOeval(iouType=self.params.iouType, sigmas=self.sigmas, use_area=False)
            group_eval.params = copy.deepcopy(params)
            group_eval.params.imgIds = [image_ids[i] for i in indices]
            group_eval._paramsEval = copy.deepcopy(group_eval.params)
            group_eval.evalImgs = list(eval_imgs[:, :, indices].flatten())
            with contextlib.redirect_stdout(io.StringIO()):
                group_eval.accumulate()
            precision = group_eval.eval["precision"][:, :, :, 0, :]
            valid = precision[precision > -1]
            results.append(round(float(np.mean(valid)), 4) if valid.size else -1.0)
        return results
