"""
================================================================================
DART CHALLENGE: STM32 SERI PORT SURUCUSU (FCS COMMUNICATOR)
================================================================================
`turret_core.comm.ChallengeCommunicator` tabanini `turret_dart.config.CONFIG`
baudrate ayarina baglar.
================================================================================
"""

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    serial = None

from turret_core.comm import ChallengeCommunicator
from turret_dart.config import CONFIG


class FCSCommunicator(ChallengeCommunicator):
    """STM32 mikrodenetleyici ile ikili paket uzerinden konusan iletisim sinifi."""

    _DEFAULT_BAUDRATE = CONFIG.hardware.baudrate

    @staticmethod
    def _serial_module():
        return serial
