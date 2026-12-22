"""The parts of `Rice` that can be swapped."""

from .climate import AR5Carbon as AR5Carbon
from .climate import CarbonModel as CarbonModel
from .climate import DFairCarbon as DFairCarbon
from .climate import DFairTemperature as DFairTemperature
from .climate import DiceCarbon as DiceCarbon
from .climate import DiceTemperature as DiceTemperature
from .climate import FairCarbon as FairCarbon
from .climate import FairTemperature as FairTemperature
from .climate import TemperatureModel as TemperatureModel
from .economy import ArmingtonConsumption as ArmingtonConsumption
from .economy import backstop_abatement_cost as backstop_abatement_cost
from .economy import crra_utility as crra_utility
from .economy import dice_damages as dice_damages
from .economy import quadratic_damages as quadratic_damages
from .trade import BidLimitTrade as BidLimitTrade
from .trade import NoTrade as NoTrade
from .trade import TradeModel as TradeModel
from .trade import TradeOutcome as TradeOutcome
