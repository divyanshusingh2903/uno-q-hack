"""
Real SpecAugment (Park et al. 2019): frequency and time masking bars applied
directly to a normalized log-mel spectrogram (values in [0, 1], mask value 0
== the -80dB noise floor). Distinct from train.py's existing augment(), which
only does roll/gain/noise -- masking blocks out contiguous regions to force
the model to rely on distributed cues instead of a few salient bins/frames,
which is the standard fix for the "loss drops, Score doesn't" plateau seen
on the respiratory head so far.
"""
import tensorflow as tf


def _mask_axis(x, axis, mask_max, n_masks):
    """Zero out `n_masks` random contiguous bands along `axis`, each up to
    `mask_max` wide. Works for axis=0 (mel/frequency) or axis=1 (time),
    on either a bare (N_MELS, N_FRAMES) spectrogram or one with a trailing
    channel dim (N_MELS, N_FRAMES, 1) -- the shape actually used by the
    train.py/distill_resp_student.py tf.data pipelines."""
    rank = x.shape.rank
    size = tf.shape(x)[axis]
    for _ in range(n_masks):
        width = tf.random.uniform([], 0, mask_max + 1, dtype=tf.int32)
        width = tf.minimum(width, size)
        start = tf.random.uniform([], 0, size - width + 1, dtype=tf.int32)
        idx = tf.range(size)
        band = (idx >= start) & (idx < start + width)
        mask_shape = [1] * rank
        mask_shape[axis] = -1
        band = tf.reshape(band, mask_shape)
        x = tf.where(band, tf.zeros_like(x), x)
    return x


def spec_augment(x, freq_mask_max=8, time_mask_max=40, n_freq_masks=2, n_time_masks=2):
    """x: (N_MELS, N_FRAMES) or (N_MELS, N_FRAMES, 1) normalized log-mel
    spectrogram in [0, 1]."""
    x = _mask_axis(x, axis=0, mask_max=freq_mask_max, n_masks=n_freq_masks)
    x = _mask_axis(x, axis=1, mask_max=time_mask_max, n_masks=n_time_masks)
    return x
