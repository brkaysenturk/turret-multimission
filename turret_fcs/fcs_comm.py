"""
================================================================================
MODUL: DONANIM HABERLESME VE SERI PORT PROTOKOLU (FCS COMMUNICATOR / UART)
================================================================================
`turret_core.comm.TurretCommunicator` taban sinifini kullanir; `turret_fcs`
icin geriye donuk tum nitelik/metot sozlesmelerini (`@property is_connected`,
`residue_pan`/`residue_tilt`, `_find_target_port`, `_consume_rx_buffer`) korur.
================================================================================
"""

try:
    import serial
    import serial.tools.list_ports
except ImportError:  # optional hardware dependency; FCS still runs without a serial port
    serial = None

from turret_core.comm import TurretCommunicator


class FCSCommunicator(TurretCommunicator):
    """
    STM32 mikrodenetleyicisi ile tek bir seri port uzerinden Full-Duplex
    ve Saf Binary (ikili) paket protokolu ile calisan iletisim sinifi.
    """

    @staticmethod
    def _serial_module():
        return serial
