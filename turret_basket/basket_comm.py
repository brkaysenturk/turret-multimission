"""
================================================================================
BASKET CHALLENGE: STM32 SERI PORT SURUCUSU (FCS COMMUNICATOR)
================================================================================
`turret_core.comm.ChallengeCommunicator` tabanini `turret_basket.config.CONFIG`
baudrate ayarina baglar.
================================================================================
"""

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

from turret_basket.config import CONFIG
from turret_core.comm import ChallengeCommunicator


class FCSCommunicator(ChallengeCommunicator):
    """STM32 mikrodenetleyici ile ikili paket uzerinden konusan iletisim sinifi."""

    _DEFAULT_BAUDRATE = CONFIG.hardware.baudrate

    @staticmethod
    def _serial_module():
        return serial
