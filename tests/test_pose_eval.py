import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from xtcocotools.coco import COCO
from xtcocotools.cocoeval import COCOeval

from datasets import crowdpose_eval, ehpt_eval, exlpose_eval
from util.pose_eval import PoseCOCOeval


def annotation(ann_id, image_id):
    points = [[30 + (i % 4) * 12, 40 + (i // 4) * 20, 2] for i in range(14)]
    return {
        "id": ann_id, "image_id": image_id, "category_id": 1,
        "bbox": [10, 20, 100, 160], "keypoints": np.asarray(points).flatten().tolist(),
        "num_keypoints": 14, "iscrowd": 0,
    }


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    data = {
        "images": [{"id": i, "width": 256, "height": 256, "crowdIndex": crowd}
                   for i, crowd in [(11, .1), (22, .5), (33, .9)]],
        "annotations": [annotation(0, 11), annotation(1, 22), annotation(2, 33)],
        "categories": [{"id": 1, "name": "person"}],
    }
    for relative in ["Annotations/ExLPose_test_WL.json", "json/crowdpose_test.json", "ehpt-xc.json"]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    for variable in ["EDPOSE_ExLPose_PATH", "EDPOSE_CrowdPose_PATH", "EDPOSE_EHPT_PATH"]:
        monkeypatch.setenv(variable, str(tmp_path))
    return tmp_path, data


def prediction(ann, offset=0):
    points = torch.tensor(ann["keypoints"], dtype=torch.float64).reshape(1, 14, 3)
    points[:, :, :2] += offset
    x, y, w, h = ann["bbox"]
    return {"scores": torch.tensor([.9]), "labels": torch.tensor([1]),
            "keypoints": points, "boxes": torch.tensor([[x, y, x + w, y + h]], dtype=torch.float64)}


def make_wrapper(module):
    if module is exlpose_eval:
        return module.CocoEvaluator(None, ["bbox", "keypoints"], SimpleNamespace(stage="wl"))
    return module.CocoEvaluator(None, ["bbox", "keypoints"])


def test_exlpose_batches_match_native_evaluation_without_crowd_index(dataset):
    root, data = dataset
    for image in data["images"]:
        del image["crowdIndex"]
    # Area metadata must not override the dataset's bbox-based convention.
    for ann in data["annotations"]:
        ann["area"] = 1_000_000
    path = root / "Annotations/ExLPose_test_WL.json"
    path.write_text(json.dumps(data))
    wrapper = make_wrapper(exlpose_eval)
    predictions = {a["image_id"]: prediction(a, offset=8) for a in data["annotations"][:2]}
    predictions[33] = {}
    wrapper.update({11: predictions[11]})
    wrapper.update({22: predictions[22], 33: predictions[33]})
    wrapper.synchronize_between_processes()
    wrapper.accumulate()
    wrapper.summarize()
    for mode in ["bbox", "keypoints"]:
        gt = COCO(str(path))
        dt = gt.loadRes(wrapper.prepare(predictions, mode))
        reference = COCOeval(
            gt, dt, mode,
            sigmas=np.array([.79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89, .79, .79]) / 10,
            use_area=False,
        )
        reference.evaluate()
        reference.accumulate()
        reference.summarize()
        for field in ["precision", "recall", "scores"]:
            np.testing.assert_array_equal(wrapper.coco_eval[mode].eval[field], reference.eval[field])
        np.testing.assert_array_equal(wrapper.coco_eval[mode].stats, reference.stats)
    assert wrapper.coco_eval["keypoints"].params.iouType == "keypoints"
    assert len(wrapper.coco_eval["keypoints"].stats) == 10


def test_perfect_match_to_annotation_zero_counts_as_true_positive(dataset):
    root, data = dataset
    gt = COCO(str(root / "Annotations/ExLPose_test_WL.json"))
    ann = data["annotations"][0]
    dt = gt.loadRes([{"image_id": 11, "category_id": 1, "score": .9, "keypoints": ann["keypoints"]}])
    evaluator = PoseCOCOeval(gt, dt)
    evaluator.params.imgIds = [11]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    assert evaluator.stats[0] == pytest.approx(1)


@pytest.mark.parametrize("module", [crowdpose_eval, ehpt_eval])
def test_crowd_groups_use_all_batches_and_leave_overall_results_intact(dataset, module):
    _, data = dataset
    wrapper = make_wrapper(module)
    for ann in data["annotations"]:
        wrapper.update({ann["image_id"]: {} if ann["image_id"] == 22 else prediction(ann)})
    wrapper.synchronize_between_processes()
    wrapper.accumulate()
    evaluator = wrapper.coco_eval["keypoints"]
    precision = evaluator.eval["precision"].copy()
    wrapper.summarize()
    assert evaluator.params.iouType == "keypoints_crowd"
    np.testing.assert_allclose(evaluator.stats[6:], [1, 0, 1])
    np.testing.assert_array_equal(evaluator.eval["precision"], precision)
    assert evaluator.params.imgIds == [11, 22, 33]
    stats = evaluator.stats.copy()
    wrapper.summarize()
    np.testing.assert_array_equal(evaluator.stats, stats)


def test_crowd_groups_after_rank_merge_and_sampler_duplicates(dataset, monkeypatch):
    _, data = dataset
    first, second = make_wrapper(crowdpose_eval), make_wrapper(crowdpose_eval)
    first.update({11: prediction(data["annotations"][0]), 22: {}})
    second.update({33: prediction(data["annotations"][2]), 11: prediction(data["annotations"][0])})
    # Exercise the actual merge with the two ranks' records, including the
    # duplicate image produced by a padded distributed sampler.
    gathers = []
    for mode in first.iou_types:
        gathers.append([first.img_ids, second.img_ids])
        gathers.append([np.concatenate(first.eval_imgs[mode], 2), np.concatenate(second.eval_imgs[mode], 2)])
    gather_results = iter(gathers)
    monkeypatch.setattr(crowdpose_eval, "all_gather", lambda _: next(gather_results))
    first.synchronize_between_processes()
    first.accumulate()
    first.summarize()
    evaluator = first.coco_eval["keypoints"]
    assert evaluator.params.imgIds == [11, 22, 33]
    np.testing.assert_allclose(evaluator.stats[6:], [1, 0, 1])


def test_empty_crowd_groups_return_minus_one(dataset):
    _, data = dataset
    wrapper = make_wrapper(ehpt_eval)
    wrapper.update({11: prediction(data["annotations"][0])})
    wrapper.synchronize_between_processes()
    wrapper.accumulate()
    wrapper.summarize()
    np.testing.assert_allclose(wrapper.coco_eval["keypoints"].stats[6:], [1, -1, -1])


@pytest.mark.parametrize("mode, ignored", [("keypoints", False), ("keypoints_crowd", True)])
def test_crowd_ignore_rule_remains_dataset_specific(dataset, mode, ignored):
    root, data = dataset
    # CrowdPose may declare zero visible joints while retaining occluded v=1 points.
    ann = data["annotations"][0]
    ann["num_keypoints"] = 0
    ann["keypoints"][2::3] = [1] * 14
    path = root / "ignore-rule.json"
    path.write_text(json.dumps(data))
    gt = COCO(str(path))
    evaluator = PoseCOCOeval(gt, gt.loadRes([]), mode)
    evaluator._prepare()
    assert bool(evaluator._gts[11, 1][0]["ignore"]) is ignored
