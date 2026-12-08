"""Technical alignment of explicit levels and sides, with no inference."""

from __future__ import annotations

from collections import defaultdict

from .contracts import Capability, Feature

MFE = Capability("mfe", "Техническое согласование данных", "1.0", ("alignment_groups",))


def align(features: list[Feature]):
    """Index features by stated anatomy without modifying the source records."""
    groups = defaultdict(list)
    for index, feature in enumerate(features):
        if feature.level is not None:
            groups[(feature.level, feature.side)].append(index)
    return [
        {"level": level, "side": side, "feature_indices": indices}
        for (level, side), indices in groups.items()
    ]
