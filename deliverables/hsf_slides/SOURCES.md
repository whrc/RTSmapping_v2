# Sources for numbers that come from outside this repository

Checked on 2026-12-02 against the pages named. Slide numbers are the file numbers (`slide6_carbon` and so on). Numbers from this project's own
products are computed by `stats.py` and are not listed here.

| Slide | Statement on the slide | Source text | Citation |
|---|---|---|---|
| 6 (why it matters) | The permafrost region holds about twice the carbon in the atmosphere | "...totaling approximately twice the amount of carbon as is in Earth's atmosphere." | Natali et al. 2021, *PNAS* 118(21), e2100163118, doi:10.1073/pnas.2100163118 |
| 6 (why it matters) | Abrupt thaw is expected on under 20% of the permafrost zone and could affect half of its carbon | "Abrupt thaw will probably occur in <20% of the permafrost zone but could affect half of permafrost carbon through collapsing ground, rapid erosion and landslides." | Turetsky et al. 2020, *Nature Geoscience* 13, 138–143, doi:10.1038/s41561-019-0526-0 (abstract) |
| 6 (why it matters) | Most models simulate only gradual thaw and underestimate the carbon released | "models considering only gradual permafrost thaw are substantially underestimating carbon emissions from thawing permafrost" (Turetsky 2020); "thawing is simulated as a gradual top-down process, ignoring critical nonlinear processes such as wildfire-induced and abrupt thaw" (Natali 2021) | as above |
| 6 | Soil carbon map and the carbon figure | Northern Circumpolar Soil Carbon Database v2, 0.05° grids, soil organic carbon content 0–100, 100–200, 200–300 cm. Gridded files are in hg C per m²; `stats.py` multiplies by 0.1 to get kg C per m². Licence CC BY 4.0. | Hugelius et al. 2013, Bolin Centre Database, doi:10.17043/ncscd-2; *Earth System Science Data* 5, 3–13, doi:10.5194/essd-5-3-2013 |
| 5 | Earlier inventory | ARTS v6.0.0 main dataset (`TrainClass = Positive`) | ARTS: the Arctic Retrogressive Thaw Slumps data set, github.com/whrc/ARTS |
| 2, 4 | Satellite imagery | PlanetScope quarterly basemap, July–September 2025 | Imagery © 2025 Planet Labs PBC |
| 3 | United States area for the comparison | 9,833,517 km² total area | US Census Bureau figure; rounded comparison only ("about twice") |
| 2 | Football field for the comparison | 120 × 53⅓ yards = 5,351 m² (American football field with end zones) | rounded comparison only |

Notes
- "Twice the atmosphere" is Natali et al.'s statement about the whole permafrost-region store. It is not paired on the slide with the ~1,300 billion tonne soil figure of Hugelius et al. 2014 (doi:10.5194/bg-11-6573-2014), which is about 1.5 times today's atmosphere; that figure is not used.
- Slide 3 ground detail: PlanetScope basemap, about 3 m per pixel (`data/version.json`, `imagery_source`). The map's own grid cell is 4.78 m in Web Mercator, which is 1.2-3.1 m on the ground between 76 and 50 degrees north.
- Slide 6 uses each slump's conservative outline (the 0.65 contour, `area_m2_t65`). The wider 0.30 outline (`area_m2`) gives the higher figures quoted in small print.
- Not checked, so not used: IPCC AR6 wording; the Schuur 2015 and 2022 full texts.
- Colour maps in the figures: Crameri, F. (2018), Scientific colour maps, Zenodo, doi:10.5281/zenodo.1243862.
