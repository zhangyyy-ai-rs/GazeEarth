"""Question-grounded answering; no reference labels or dataset-specific policy."""
from __future__ import annotations

import math
import re

from PIL import ImageDraw

from .anchors import _BOX_PATTERN, _SIZE_PATTERNS

ANSWER_PROTOCOL_ID = "gazeearth-grounded-marker-v1"
GUIDANCE = (
    'Use the supplied answer options. For a question requesting one answer, choose '
    'the single best-supported option. For a question requesting all applicable '
    'categories, evaluate each option and include every supported category, not just '
    'the dominant one; exclude unsupported categories. Keep the evidence explanation '
    'brief and give a final selection rather than repeatedly reconsidering the same '
    'alternatives. Write only the selected option letter(s) inside the final answer '
    'tags, using commas for multiple selections.\n'
)
MARKER_NOTE = (
    'The black-and-white outline is an artificial locator for the target specified '
    'in the question. Inspect the original scene content inside it. Ignore the '
    'outline itself when judging object color, shape, or category.\n'
)


def grounded_prompt(base_prompt: str, *, marked: bool = False) -> str:
    return base_prompt.replace('Question: ', GUIDANCE + (MARKER_NOTE if marked else '') + 'Question: ', 1)


def axis_map(value, source, target):
    if value <= source[0]:
        return float(target[0])
    if value >= source[-1]:
        return float(target[-1])
    for a, b, c, d in zip(source, source[1:], target, target[1:]):
        if b > a and a <= value <= b:
            return c + (value-a)*(d-c)/(b-a)
    raise ValueError('No nonempty mapping segment')


def map_target(anchor: dict, layout: dict, sizes: list) -> dict | None:
    if not anchor['resolved']:
        return None
    i = anchor['source_index']
    mapping = layout['mapping'][i]
    w, h = sizes[i]
    ow, oh = mapping['overview_size']
    if w != ow or h-oh != 36:
        raise ValueError('Unexpected overview wrapper; refuse guessed coordinates')
    box = anchor['mapped_bbox']
    if 'axis_mapping' in mapping:
        axes = mapping['axis_mapping']
        xs, xt = axes['x_original_source_breaks'], axes['x_target_breaks']
        ys, yt = axes['y_original_source_breaks'], axes['y_target_breaks']
    else:
        xs, xt = [0, mapping['source_size'][0]], [0, ow]
        ys, yt = [0, mapping['source_size'][1]], [0, oh]
    displayed = [axis_map(box[0], xs, xt), axis_map(box[1], ys, yt)+36,
                 axis_map(box[2], xs, xt), axis_map(box[3], ys, yt)+36]
    if not (0 <= displayed[0] < displayed[2] <= w and 0 <= displayed[1] < displayed[3] <= h):
        raise ValueError('Target maps outside the answer view')
    return {'displayed_bbox_xyxy': displayed, 'displayed_size': [w, h]}


def target_question(question: str, source_index: int) -> str:
    stem, separator, options = question.partition('\nOptions:')
    if len(list(_BOX_PATTERN.finditer(stem))) != 1:
        raise ValueError('Target outlining requires exactly one explicit question box')
    stem = _BOX_PATTERN.sub('', stem)
    for pattern in _SIZE_PATTERNS:
        stem = pattern.sub('', stem)
    stem = re.sub(r'\s+', ' ', stem).strip(' .')
    return (stem + f'. The target is indicated by the outlined rectangle in image I{source_index+1}.'
            + separator + options)


def mark_image(image, box):
    """Draw outside the target and restore its entire integer pixel envelope."""
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
        raise ValueError('Invalid target box')
    protected = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for pad, color, width in [(6, 'white', 2), (4, 'black', 2)]:
        rect = (max(0, protected[0]-pad), max(0, protected[1]-pad),
                min(image.width-1, protected[2]+pad), min(image.height-1, protected[3]+pad))
        draw.rectangle(rect, outline=color, width=width)
    out.paste(image.crop(protected), protected[:2])
    return out


def prepare_grounded_answer(question, images, anchor, layout, base_prompt):
    """Map question-provided coordinates through the actual warp, never GT boxes."""
    mapped = map_target(anchor, layout, [image.size for image in images])
    if mapped is None:
        return grounded_prompt(base_prompt(question)), images, None
    index = anchor['source_index']
    marked = list(images)
    marked[index] = mark_image(images[index], mapped['displayed_bbox_xyxy'])
    revised = target_question(question, index)
    return grounded_prompt(base_prompt(revised), marked=True), marked, mapped
