"""
Header-Only CachedDistances Subclass.

Provides an isolated ``CachedDistances`` subclass for header-only inference and
validation runs, using ``HeaderOnlySpecimenLoader``, ``HeaderOnlyMessageComparator``,
and dedicated on-disk cache file prefixes so header-only caches never collide with
standard full-payload analysis caches.
"""

from nemere.core.evaluationHelpers import CachedDistances
from nemere.core.headerOnlyLoader import HeaderOnlySpecimenLoader
from nemere.core.loader import SpecimenLoader
from nemere.core.pcapImporter import LINK_LAYER
from nemere.validation.dissectorMatcher import BaseComparator
from nemere.validation.headerOnlyDissection import HeaderOnlyMessageComparator


class HeaderOnlyCachedDistances(CachedDistances):
    """
    CachedDistances subclass for header-only L2-L4 analysis runs.
    """

    def __init__(self, pcapfilename: str, analysisTitle: str, layer: int = LINK_LAYER):
        super().__init__(pcapfilename, analysisTitle, layer=layer)

    def _create_specimen_loader(self) -> SpecimenLoader:
        return HeaderOnlySpecimenLoader(self.pcapfilename, self.layer)

    def _create_comparator(self) -> BaseComparator:
        if self.dissect_groundtruth:
            return HeaderOnlyMessageComparator(self.specimens, layer=self.layer, debug=self.debug)
        return BaseComparator(self.specimens, layer=self.layer, debug=self.debug)

    def _cache_prefix(self) -> str:
        return "cache-dc-headeronly" if self.dissect_groundtruth else "cache-dc-headeronly-nogt"
