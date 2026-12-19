#-----------------------------------------------------------------------------
# This file is part of the 'axi-pcie-core'. It is subject to
# the license terms in the LICENSE.txt file found in the top-level directory
# of this distribution and at:
#    https://confluence.slac.stanford.edu/display/ppareg/LICENSE.html.
# No part of the 'axi-pcie-core', including this file, may be
# copied, modified, propagated, or distributed except according to the terms
# contained in the LICENSE.txt file.
#-----------------------------------------------------------------------------

import pyrogue              as pr
from psdaq.utils import enable_lcls2_pgp_pcie_apps # to get surf
import surf.axi             as axi
import surf.devices.micron  as micron
import surf.devices.nxp     as nxp
import surf.devices.silabs  as silabs
import surf.xilinx          as xil
import axipcie              as pcie

import xpm
import kcu
import click
import struct

class QSFPMonitor(pr.Device):
    def __init__(self,
                 name        = 'QSFPMonitor',
                 description = 'QSFP monitoring and diagnostics',
                 **kwargs):
        super().__init__(
            name        = name,
            description = description,
            **kwargs
        )

        self.add(pr.RemoteVariable(
            name      = 'page',
            offset    = (127<<2),
            bitSize   = 8,
            verify    = False,
            mode      = 'RW',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'TmpVccBlock',
            offset    = (22<<2),
            bitSize   = 32*6,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'RxPwrBlock',
            offset    = (34<<2),
            bitSize   = 32*8,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'TxBiasBlock',
            offset    = (42<<2),
            bitSize   = 32*8,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'TxPwrBlock',
            offset    = (50<<2),
            bitSize   = 32*8,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'BaseIdBlock',
            offset    = (128<<2),
            bitSize   = 32*3,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'DateBlock',
            offset    = (212<<2),
            bitSize   = 32*6,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'DiagnType',
            offset    = (220<<2),
            bitSize   = 32,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

        self.add(pr.RemoteVariable(
            name      = 'VendorName',
            offset    = (148<<2),
            bitSize   = 32*16,
            mode      = 'RO',
            bulkOpEn  = False, # exclude from Root.start()'s unconditional initial read -- can be a real, possibly-absent, I2C transaction
        ))

    def getDate(self):
        self.page.set(0)
        v = self.DateBlock.get()
        def toChar(sh,w=v):
            return (w>>(32*sh))&0xff

        r = '{:c}{:c}/{:c}{:c}/20{:c}{:c}'.format(toChar(2),toChar(3),toChar(4),toChar(5),toChar(0),toChar(1))
        return r

    def getRxPwr(self):  #mW
        #self.page.set(0)
        v = self.RxPwrBlock.get()

        def word(a,o):
            return (a >> (32*o))&0xff
        def tou16(a,o):
            return struct.unpack('H',struct.pack('BB',word(a,o+1),word(a,o)))[0]
        def pwr(lane,v=v):
            p = tou16(v,2*lane)
            return p * 0.0001
                
        return (pwr(0),pwr(1),pwr(2),pwr(3))

    def getTxPwr(self):  #mW
        #self.page.set(0)
        v = self.TxPwrBlock.get()

        def word(a,o):
            return (a >> (32*o))&0xff
        def tou16(a,o):
            return struct.unpack('H',struct.pack('BB',word(a,o+1),word(a,o)))[0]
        def pwr(lane,v=v):
            p = tou16(v,2*lane)
            return p * 0.0001
                
        return (pwr(0),pwr(1),pwr(2),pwr(3))

    def getTxBiasI(self):  #mA
        #self.page.set(0)
        v = self.TxBiasBlock.get()

        def word(a,o):
            return (a >> (32*o))&0xff
        def tou16(a,o):
            return struct.unpack('H',struct.pack('BB',word(a,o+1),word(a,o)))[0]
        def pwr(lane,v=v):
            p = tou16(v,2*lane)
            return p * 0.002
                
        return (pwr(0),pwr(1),pwr(2),pwr(3))

class AxiPcieCore(pr.Device):
    """This class maps to axi-pcie-core/shared/rtl/AxiPcieReg.vhd"""
    def __init__(self,
                 name        = 'AxiPcieCore',
                 description = 'Base components of the PCIe firmware core',
                 useBpi      = False,
                 useSpi      = False,
                 numDmaLanes = 2,
                 boardType   = None,
                 **kwargs):
        super().__init__(description=description, **kwargs)

        self.numDmaLanes = numDmaLanes
        self.startArmed  = True
        self.boardType   = boardType

        # PCI PHY status
        self.add(xil.AxiPciePhy(
            offset       = 0x10000,
            expand       = False,
        ))

        # AxiVersion Module
        self.add(kcu.PcieAxiVersion(
            offset       = 0x20000,
            expand       = False,
        ))

        # Check if using BPI PROM
        if (useBpi):
            self.add(micron.AxiMicronP30(
                offset       =  0x30000,
                expand       =  False,
                hidden       =  True,
            ))

        # Check if using SPI PROM
        if (useSpi):
            for i in range(2):
                self.add(micron.AxiMicronN25Q(
                    name         = f'AxiMicronN25Q[{i}]',
                    offset       =  0x40000 + (i * 0x10000),
                    expand       =  False,
                    addrMode     =  True, # True = 32-bit Address Mode
                    hidden       =  True,
                ))

        # DMA AXI Stream Inbound Monitor
        self.add(axi.AxiStreamMonAxiL(
            name        = 'DmaIbAxisMon',
            offset      = 0x60000,
            numberLanes = self.numDmaLanes,
            expand      = False,
        ))

        # DMA AXI Stream Outbound Monitor
        self.add(axi.AxiStreamMonAxiL(
            name        = 'DmaObAxisMon',
            offset      = 0x68000,
            numberLanes = self.numDmaLanes,
            expand      = False,
        ))

        # Check for the SLAC GEN4 PGP Card
        if boardType == 'SlacPgpCardG4':

            pass

        elif boardType == 'Kcu1500':

            self.add(pr.RemoteVariable(
                name        = 'I2cMux',
                description = 'Bus selector',
                offset      = 0x7_0000,
                bitSize     = 8,
                bitOffset   = 0,
                base        = pr.UInt,
                mode        = 'RW',
                verify      = False
            ))

            self.add(QSFPMonitor(
                name   = 'QSFP',
                offset = 0x7_0400,
            ))

            self.add(xpm.Si570(
                name    = 'Si570',
                offset  = 0x7_0800,
                enabled = False
            ))

        elif boardType == 'C1100':
            self.add(axi.AxiLiteMasterProxy(
                name   = 'AxilBridge',
                offset = 0x70000,
            ))

            qsfpOffset = [0x0F_00_0000, 0x0F_10_0000]

            self.add(xpm.Si5394(
                offset  = 0x70000,
                memBase = self.AxilBridge.proxy,
                enabled = False, # enabled=False because I2C are slow transactions and might "log jam" register transaction pipeline
            ))

            self.add(pcie.CmsSubsystem(
                name       = 'CmsBridge',
                offset     = 0x8000_0000,
                memBase    = self.AxilBridge.proxy,
                moduleType = 'QSFP',
                numCages   = 2,
            ))

            for i in range(2):
                present = pr.LocalVariable(name=f'CagePresent[{i}]', value=True,
                                        mode='RW', hidden=True)
                self.add(present)

                self.add(QSFPMonitor(
                    name    = f'Qsfp[{i}]',
                    offset  = qsfpOffset[i],
                    memBase = self.CmsBridge.proxy,
                    enabled = False, # enabled=False because I2C are slow transactions and might "log jam" register transaction pipeline
                    enableDeps = [present],   # gate it on this flag
                ))

    def _QSFP(self,index):
        if self.boardType == 'Kcu1500':
            self.I2cMux.set((1<<4) if index==0 else (1<<index))
            return self.QSFP
        if self.boardType == 'C1100':
            # Newer pyrogue exposes bracket-named children ('Qsfp[0]') as a
            # NodeArray on the plain attribute ('self.Qsfp[0]') instead of a
            # literal attribute named 'Qsfp[0]'; support both.
            try:
                return getattr(self,f'Qsfp[{index}]')
            except AttributeError:
                return self.Qsfp[index]
        return None

    def _start(self):
        # Device._start()'s default recursion (interfaces, then every child's
        # _start()), with CmsBridge/Si5394 pulled out of the loop -- a CMS
        # mailbox startup failure (e.g. the 5s HOST_STATUS2_REG timeout in
        # CmsSubsystem._start()) must not take down PGP/timing/DMA startup.
        for intf in self._ifAndProto:
            if hasattr(intf, "_start"):
                intf._start()
        for name, d in self.devices.items():
            if name in ('CmsBridge', 'Si5394'):
                continue
            d._start()

        self._cmsOk = True
        try:
            if hasattr(self, 'CmsBridge'):
                self.CmsBridge._start()
            if hasattr(self, 'Si5394'):
                self.Si5394._start()
        except Exception as e:
            self._cmsOk = False
            click.secho(f'WARNING: {self.path}: CMS mailbox startup failed, '
                        f'QSFP monitoring disabled: {e}', bg='cyan')

        DMA_SIZE_G = self.AxiVersion.DMA_SIZE_G.get()
        if ( self.numDmaLanes is not DMA_SIZE_G ) and (self.startArmed):
            self.startArmed = False
            click.secho(f'WARNING: {self.path}.numDmaLanes = {self.numDmaLanes} != {self.path}.AxiVersion.DMA_SIZE_G = {DMA_SIZE_G}', bg='cyan')

        # Permanently disable an EMPTY QSFP cage before anything (application
        # code, GUI click, or pyrogue's own background variable polling) ever
        # reads it. A register read on an empty cage triggers a real I2C
        # transaction that the CMS firmware NAKs ('RESP: 10'); worse, a failed
        # transaction can jam the CMS Mailbox's single worker thread for every
        # cage, not just this one. QSFP_MODPRS_L is a GPIO status read at the
        # connector via CMS_OP_READ_MODULE_LOW_SPEED_IO, not an I2C transaction
        # to the module, so it's safe to read even with nothing plugged in.
        # 0 = present.
        if self._cmsOk and self.boardType == 'C1100' and hasattr(self, 'CmsBridge'):
            for i in range(2):
                lowSpeedIo = self.CmsBridge.node(f'QsfpLowSpeedIo[{i}]')
                if lowSpeedIo is None:
                    continue

                try:
                    present = lowSpeedIo.QSFP_MODPRS_L.get(read=True) == 0
                except Exception as e:
                    click.secho(f'WARNING: {self.path}: QSFP_MODPRS_L read failed '
                                f'for cage {i}, treating as absent: {e}', bg='cyan')
                    present = False

                xcvr = self._QSFP(i)
                if present:
                    # Qsfp[i] starts disabled (enabled=False at construction,
                    # to avoid log-jamming the register pipeline with slow
                    # I2C transactions at startup); permanently enable it now
                    # that a module is confirmed present.
                    xcvr.enable.set(True)
                else:
                    # updateGroup() alone is not enough: enableDeps recompute
                    # happens on pyrogue's asynchronous update-queue worker
                    # thread, not synchronously inside the 'with' block --
                    # without the explicit _doUpdate(), a read could slip
                    # through before the dependency actually takes effect.
                    with self.root.updateGroup():
                        self.node(f'CagePresent[{i}]').set(False)
                    xcvr.enable._doUpdate()
