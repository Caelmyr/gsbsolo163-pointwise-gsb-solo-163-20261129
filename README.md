# DialBench

DialBench is a local workbench for original photos of bench analog dials. Mark a common hub and two observed tip positions to read the source needle rails and terminal flanks. The printed scale reader instead compares two supplied graduation rings on the same face. Each geometry can be saved and selected in its own repeat tool on an already aligned capture. [NIST documents instrument principles for pointers and graduated scales.](https://nvlpubs.nist.gov/nistpubs/Legacy/hb/nbshandbook22.pdf)

Run `docker compose up --build -d` here and visit `http://127.0.0.1:8221`. Open **Dial target G-3**, choose **Needle rail ledger** and mark the three original points or load the supplied exercise positions. Use **Save finding**, choose an aligned dial repeat and select the finding from **Saved needle rail** in **Needle repeat check**. The independent **Graduation arc ledger** and **Graduation repeat check** do the same with original printed scale marks.

## Pointer milliammeter A-7 calibration

Open **milliammeter A-7** for a second procedural fixture: current-standard photographs of one old pointer milliammeter. Every photo shares the same original hub and carries one unique pure-red needle-tip cell in the upper-right reading arc; angles use 0 degrees to the right and 90 degrees up. The reader only accepts a zero bias and one positive gain, so the whole table shares one coefficient pair:

1. Choose **Needle rail ledger** (the `ammeter-calibration` operation), select the five `dial-face` standard photos and load the exercise values, or supply one `standards` row per photo with `applied_ma`, `tolerance_ma` and, for the two high-precision work points, their narrower `tolerance_ma` plus `ordinary_tolerance_ma`.
2. **Save finding** stores the actual enterable coefficients, every per-point commitment (ordinary, narrow, or ordinary-only) and the original red-tip photographs. When the ordinary bands contradict each other no qualified table is produced. If both narrow points fit one pair they are both kept; otherwise one narrow point is kept and the rest are explicitly delivered at ordinary precision.
3. In **Needle repeat check** (`ammeter-repeat`), pick an independent same-grid repeat photo, the saved ledger and the applied standard being repeated. The angle is re-read from that photo's own red tip and judged against the tolerance actually stored for the point. A repeat verifies only inside the promised band; a tip cell with no surviving original evidence is held pending and an out-of-band reading cannot be verified.

The four G-3 captures and support images are procedural. Measured light is linearized from original 8-bit RGB. The workbench measures image evidence in original detector positions and apparent headings, without assigning calibration values to unknown instruments. Upload PNG, TIFF, JPEG or WebP files up to 1024 pixels on each side and at most 750,000 pixels total. A separate monochrome support mask is optional.

The generic original image viewer, photometry, output review and archive reuse code from CapillaryBench. Dial rails, printed arcs, their two repeat readers and the G-3 exercise are native to DialBench.
