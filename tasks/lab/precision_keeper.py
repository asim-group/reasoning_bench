"""Concealed two-stage latch with three disjoint depth bands per channel."""

from itertools import product

from .double_keeper import _fixture

# Independent full factorials. The second fixture set shifts each band
# and permutes the assignments to avoid repeating the row-major order.
_NOMINAL = tuple(product((12, 18, 24), repeat=2))
_SHIFTED = tuple(product((12.5, 18.5, 23.5), repeat=2))
_TRANSFER_ORDER = (5, 6, 1, 7, 2, 3, 8, 4, 0)
_DEPTHS_MM = {
    **dict(enumerate(_NOMINAL, start=192)),
    **{201 + i: _SHIFTED[j] for i, j in enumerate(_TRANSFER_ORDER)},
}
PROMPT = (
    "Seat the spring latch under the second rear keeper. The rubber cap starts at "
    "(0, 0) mm and slides toward +Y. The steel ears are 10 mm thick and extend "
    "10 mm forward and back. The two covered channels span Y = 19–21 mm and "
    "Y = 46–65 mm. Each opening is 14 mm high. Its center lies 12–24 mm below "
    "the ears' resting center, independently for each channel. Release at "
    "40 ± 4 mm of travel and leave both ears against the second ceiling "
    "for 250 ms with the hand clear. You have 20 commands."
)


def covered(seed, level):
    return level == 1 and type(seed) is int and seed in _DEPTHS_MM


def build(seed, level):
    if not covered(seed, level):
        raise ValueError("Precision Spring Latch requires level 1 and seeds 192–209")
    return _fixture(*_DEPTHS_MM[seed], opening_mm=14, prompt=PROMPT)
