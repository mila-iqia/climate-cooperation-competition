"""Trade per sector from input-output tables (MRIO), and carbon border tariffs (CBAM).

The data is not part of this package: see `load_mrio`. Start reading at `env.py`.
"""

from .cbam import (
    ClubCBAM as ClubCBAM,
    DifferentialCBAM as DifferentialCBAM,
    FlatCBAM as FlatCBAM,
    by_burden as by_burden,
    by_effort as by_effort,
    by_effort_and_vulnerability as by_effort_and_vulnerability,
    by_vulnerability as by_vulnerability,
    equally as equally,
)
from .data import MRIOData as MRIOData, load_mrio as load_mrio
from .env import RiceMRIO as RiceMRIO
from .wrappers import (
    CBAMClubs as CBAMClubs,
    CBAMPenalty as CBAMPenalty,
    SectoralCBAMClubs as SectoralCBAMClubs,
)
