# DialBench

DialBench is a local workbench for original photos of bench analog dials. Mark a common hub and two observed tip positions to read the source needle rails and terminal flanks. The printed scale reader instead compares two supplied graduation rings on the same face. Each geometry can be saved and selected in its own repeat tool on an already aligned capture. [NIST documents instrument principles for pointers and graduated scales.](https://nvlpubs.nist.gov/nistpubs/Legacy/hb/nbshandbook22.pdf)

Run `docker compose up --build -d` here and visit `http://127.0.0.1:8221`. Open **Dial target G-3**, choose **Needle rail ledger** and mark the three original points or load the supplied exercise positions. Use **Save finding**, choose an aligned dial repeat and select the finding from **Saved needle rail** in **Needle repeat check**. The independent **Graduation arc ledger** and **Graduation repeat check** do the same with original printed scale marks.

The four G-3 captures and support images are procedural. Measured light is linearized from original 8-bit RGB. The workbench measures image evidence in original detector positions and apparent headings, without assigning calibration values to unknown instruments. Upload PNG, TIFF, JPEG or WebP files up to 1024 pixels on each side and at most 750,000 pixels total. A separate monochrome support mask is optional.

The generic original image viewer, photometry, output review and archive reuse code from CapillaryBench. Dial rails, printed arcs, their two repeat readers and the G-3 exercise are native to DialBench.
