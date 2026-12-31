# Live sampling on a real section: the design

Written on 30 December 2026, before any of these data was downloaded or seen. No result yet. It asks whether the
main conclusions of [the simulation](../live_sampling/README.md) hold on real tissue. The data stay out of the repository.

**Data.** Rashid et al. 2019, [syn17865732](https://doi.org/10.7303/syn17865732), CC BY-SA 4.0. Section `LUNG-1-LN`: the table of all
cells at 40x (`LUNG-1-LN_40X_master.csv`, syn19035296) and one channel of the 10x scan (`lung-1-ln_10x_1.tif`,
syn17774343). A free Synapse account is needed. The source has cell tables at 40x only: the low-resolution features must be
measured on the 10x image.

**Fields.** The cells are cut into fields of 0.42 x 0.35 mm, the 40x field of the paper, without overlap. Fields less than half covered by
tissue are left out, by one rule set before any comparison. The truth is the mean over all cells of the fields kept.

**Features.** The area of the nucleus and the log intensity of every marker with signal, each in SD of its cells. All are reported,
none is chosen by its result.

**Questions**, at 5, 10, 20 and 40 fields, 1000 draws each:

1. Fields spread out, and one per block, against random and side by side: error of the mean, and % of draws more than 0.1 and 0.2 SD off.
2. The overview: average and SD of the 10x channel, and share of the area above background, in each field. First, how well they
   predict the 40x values (cross-validated R, in whole blocks of neighbouring fields). Then *equal shares* against even in space and random.
   The two scans must first be placed on each other; if the density of cells and the 10x image do not agree after that, question 2 is not answered.
3. The most striking cells, and fields, against random ones: error and bias.

The choices are the functions of `live_sampling` (`equal_shares`, `in_blocks`, `CHOICES`), unchanged.

**Uncertainty.** The draws show the luck of the choice in this section only. The spread over features is given beside it, and features
of one section are not independent.

**What it cannot show.** One section is one case: nothing about other tissues, patients or cell cultures, or how often a
conclusion holds. Cells of a section cut at 40x borders and mistakes of the segmentation are part of the "truth".
