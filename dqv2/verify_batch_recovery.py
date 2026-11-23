"""Check exact equivalence after interrupting and resuming a real CIFAR minibatch."""
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import downstream as frozen
from downstream_resumable import train


class CheckpointSaved(Exception):
    pass


def compare():
    root = frozen.BASE
    source = frozen.V1
    original_cache, original_output = frozen.CACHE, frozen.OUT
    original_save = frozen.atomic_save
    parent = root/'cache/runtime-tmp'
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        tmp = Path(directory)
        data = tmp/'inputs'
        data.mkdir()
        for name in ('weights','images100.npy','labels_100_noisy_label.npz'):
            (data/name).symlink_to(source/name)
        groups = np.arange(60000, dtype=np.int32)
        groups[:50000] %= 512
        np.save(data/'groups100.npy', groups)
        frozen.V1 = data
        frozen.OUT = tmp/'results'
        frozen.OUT.mkdir()
        reference = tmp/'reference'
        resumed = tmp/'resumed'
        for directory in (reference,resumed):
            (directory/'checkpoints').mkdir(parents=True)
        target = '100_raw_0_11.pt'
        def pause_reference(record, file):
            original_save(record, file)
            if file.name == target:
                raise CheckpointSaved
        def pause_after_two(stage, value):
            if stage == 'batch' and value == 2:
                raise CheckpointSaved
        def pause_after_epoch(stage, value):
            if stage == 'epoch' and value == 1:
                raise CheckpointSaved
        try:
            frozen.CACHE = reference
            frozen.atomic_save = pause_reference
            try:
                frozen.train(100,'raw',0,11,'cpu',2)
            except CheckpointSaved:
                pass
            frozen.CACHE, frozen.atomic_save = resumed, original_save
            for action in (pause_after_two,pause_after_epoch):
                gc.collect()
                try:
                    train(100,'raw',0,11,'cpu',2,save_every=2,on_save=action)
                except CheckpointSaved:
                    pass
                if action == pause_after_two:
                    assert (resumed/'batch_checkpoints'/target).is_file()
                    assert not (resumed/'checkpoints'/target).exists()
            ref, got = (torch.load(d/'checkpoints'/target, weights_only=False, mmap=True)
                        for d in (reference,resumed))
            assert ref['loss'] == got['loss'] and len(ref['loss']) == 1
            assert ref['rng'] == got['rng']
            assert ref['opt']['param_groups'] == got['opt']['param_groups']
            assert ref['state'].keys() == got['state'].keys()
            assert all(torch.equal(v,got['state'][k]) for k,v in ref['state'].items())
            moments = ref['opt']['state']
            assert moments.keys() == got['opt']['state'].keys()
            for k, tensors in moments.items():
                assert tensors.keys() == got['opt']['state'][k].keys()
                assert all(torch.equal(v,got['opt']['state'][k][n]) for n,v in tensors.items())
            assert not (resumed/'batch_checkpoints'/target).exists()
            return dict(dataset='CIFAR-100',actual_images=512,batch_size=128,interrupted_after_batches=2,
                        verified_after_batches=4,loss=ref['loss'][0],model_tensors_bitwise_equal=len(ref['state']),
                        optimizer_tensors_bitwise_equal=sum(len(v) for v in moments.values()),
                        rng_identical=True,threads=2)
        finally:
            frozen.V1, frozen.CACHE, frozen.OUT, frozen.atomic_save = source, original_cache, original_output, original_save


if __name__ == '__main__':
    result = compare()
    outfile = frozen.BASE/'results/structural_revision/batch_recovery_check.json'
    outfile.with_suffix('.pending').write_text(json.dumps(result,indent=2)+'\n')
    outfile.with_suffix('.pending').replace(outfile)
    print(result,flush=True)
