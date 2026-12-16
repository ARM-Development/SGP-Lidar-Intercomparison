# Boundary-layer stability on the 2026 REAL IOP days at SGP C1

`REAL_IOP_stability_analysis.ipynb` checks how the ARM sonde PBL-height VAP
(`sgppblhtsonde1mcfarlC1.c1`) labels boundary-layer stability on eight REAL IOP days
(30 Mar, 4 Apr, 5 Apr, 26 May, 8 Jul, 2 Aug, 27 Aug, 10 Sep 2026), then tests those labels
against Doppler lidar turbulence and the Raman lidar best estimate (RLPROFBE):

1. VAP Liu-Liang regime and heights across all IOP sondes,
2. why 8 July is labelled neutral (the 5 hPa grid levels miss a shallow superadiabat),
3. Doppler lidar sigma_w^2 and turbulent depth against the sonde regime,
4. RLPROFBE time-height sections and RLPROFBE minus sonde temperature and mixing-ratio bias,
5. the daytime wet bias aloft as a QC selection effect,
6. the 26 May overnight Raman lidar failure, and the DQRs that cover the IOP days.

Figures are written to `figures/`.

ARM Live credentials are read from the environment variables `armuname` and `armtoken`
(`ARMUSER`/`ARMTOKEN` also work) and are never printed. Data download to `REAL_DATA_DIR`
(default `real_iop_data/`, git-ignored); files already on disk are reused.

Data: `sgppblhtsonde1mcfarlC1.c1`, `sgpsondewnpnC1.b1`, `sgpdlfptC1.b1`, `sgprlprofbeC1.c1`,
`sgp30smplcmask1zwangC1.c1`, `sgpmetE13.b1` (ARM Data Center).
