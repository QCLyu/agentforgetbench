from agentforgetbench.schema import Granularity
from agentforgetbench.schema.v07 import GrainKind, from_v06


def test_v06_grains_have_unambiguous_v07_aliases():
    assert from_v06(Granularity.TOKEN).kind == GrainKind.RECORD
    assert from_v06(Granularity.EPISODE).kind == GrainKind.SOURCE_BUNDLE
    assert from_v06(Granularity.SKILL).kind == GrainKind.NATIVE_GROUP


def test_native_label_is_preserved_for_cross_source_reporting():
    coordinate = from_v06(Granularity.EPISODE, native_label="lichess_move")
    assert coordinate.native_label == "lichess_move"
    assert coordinate.legacy_v06 == Granularity.EPISODE
