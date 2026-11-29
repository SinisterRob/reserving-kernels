//! Canonical published P&C actuarial benchmark datasets.
//!
//! All datasets are compiled directly into the crate as static `f64` arrays
//! with zero external I/O, making them immediately available in native tests,
//! examples, and `wasm32` targets.

use serde::{Deserialize, Serialize};

use crate::types::Triangle;

// Each function below builds its triangle with `Triangle::new` instead of returning a
// `Result`: the tables are fixed `n × n` constants with finite, non-negative observed
// values, checked by `tests::datasets_pass_try_new_validation`.

/// Short name for unobserved lower-right cells so the table columns line up.
const NAN: f64 = f64::NAN;

/// Berquist & Sherman (1977) Medical Malpractice dataset with paid, incurred,
/// reported claim counts, and closed claim counts (8×8 each).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BerquistShermanDataset {
    /// Cumulative paid loss triangle (8×8).
    pub paid: Triangle,
    /// Cumulative incurred (reported) loss triangle (8×8).
    pub incurred: Triangle,
    /// Cumulative reported claim counts triangle (8×8).
    pub reported_counts: Triangle,
    /// Cumulative closed claim counts triangle (8×8).
    pub closed_counts: Triangle,
}

/// Friedland (2010) US Industry Auto dataset (paid, reported, and earned premium).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FriedlandAutoDataset {
    /// Cumulative paid claims triangle (10×10).
    pub paid: Triangle,
    /// Cumulative reported claims triangle (10×10).
    pub reported: Triangle,
    /// Earned premium per origin year (length 10).
    pub earned_premium: Vec<f64>,
}

/// Paired Personal Auto and Commercial Auto cumulative paid triangles (10×10 each).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MultiLineAutoDataset {
    /// Personal Auto cumulative paid loss triangle (10×10).
    pub personal_auto_paid: Triangle,
    /// Commercial Auto cumulative paid loss triangle (10×10).
    pub commercial_auto_paid: Triangle,
}

/// Paired cumulative paid and incurred triangles (e.g., Quarg & Mack 2004).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PaidIncurredDataset {
    /// Cumulative paid loss triangle.
    pub paid: Triangle,
    /// Cumulative incurred (reported) loss triangle.
    pub incurred: Triangle,
}

/// Returns the Barnett & Zehnwirth (2000) `ABC` 11×11 Workers' Compensation cumulative paid
/// loss triangle (*Best Estimates for Reserves*, PCAS LXXXVII).
#[must_use]
pub fn abc() -> Triangle {
    #[rustfmt::skip]
    const DATA: [f64; 121] = [
        153638.0,  342050.0,  476584.0,  564040.0, 624388.0, 666792.0,  698030.0,  719282.0,  735904.0, 750344.0, 762544.0,
        178536.0,  404948.0,  563842.0,  668528.0, 739976.0, 787966.0,  823542.0,  848360.0,  871022.0, 889022.0,      NAN,
        210172.0,  469340.0,  657728.0,  780802.0, 864182.0, 920268.0,  958764.0,  992532.0, 1019932.0,      NAN,      NAN,
        211448.0,  464930.0,  648300.0,  779340.0, 858334.0, 918566.0,  964134.0, 1002134.0,       NAN,      NAN,      NAN,
        219810.0,  486114.0,  680764.0,  800862.0, 888444.0, 951194.0, 1002194.0,       NAN,       NAN,      NAN,      NAN,
        205654.0,  458400.0,  635906.0,  765428.0, 862214.0, 944614.0,       NAN,       NAN,       NAN,      NAN,      NAN,
        197716.0,  453124.0,  647772.0,  790100.0, 895700.0,      NAN,       NAN,       NAN,       NAN,      NAN,      NAN,
        239784.0,  569026.0,  833828.0, 1024228.0,      NAN,      NAN,       NAN,       NAN,       NAN,      NAN,      NAN,
        326304.0,  798048.0, 1173448.0,       NAN,      NAN,      NAN,       NAN,       NAN,       NAN,      NAN,      NAN,
        420778.0, 1011178.0,       NAN,       NAN,      NAN,      NAN,       NAN,       NAN,       NAN,      NAN,      NAN,
        496200.0,       NAN,       NAN,       NAN,      NAN,      NAN,       NAN,       NAN,       NAN,      NAN,      NAN,
    ];
    Triangle::new(11, 11, DATA.to_vec())
}

/// Returns the CAS `auto` 10×10 paired Personal Auto and Commercial Auto cumulative paid
/// triangles for multi-line reserving and dependence benchmarks.
#[must_use]
pub fn auto_multi_line() -> MultiLineAutoDataset {
    #[rustfmt::skip]
    const PERSONAL_AUTO_PAID: [f64; 100] = [
        101125.0, 209921.0, 266618.0, 305107.0, 327850.0, 340669.0, 348430.0, 351193.0, 353353.0, 353584.0,
        102541.0, 203213.0, 260677.0, 303182.0, 328932.0, 340948.0, 347333.0, 349813.0, 350523.0,      NAN,
        114932.0, 227704.0, 298120.0, 345542.0, 367760.0, 377999.0, 383611.0, 385224.0,      NAN,      NAN,
        114452.0, 227761.0, 301072.0, 340669.0, 359979.0, 369248.0, 373325.0,      NAN,      NAN,      NAN,
        115597.0, 243611.0, 315215.0, 354490.0, 372376.0, 382738.0,      NAN,      NAN,      NAN,      NAN,
        127760.0, 259416.0, 326975.0, 365780.0, 386725.0,      NAN,      NAN,      NAN,      NAN,      NAN,
        135616.0, 262294.0, 327086.0, 367357.0,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
        127177.0, 244249.0, 317972.0,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
        128631.0, 246803.0,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
        126288.0,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
    ];
    #[rustfmt::skip]
    const COMMERCIAL_AUTO_PAID: [f64; 100] = [
        19827.0, 44449.0, 61205.0,  77398.0,  88079.0,  95695.0,  99853.0, 104789.0, 105427.0, 106690.0,
        22331.0, 48480.0, 68789.0,  92356.0, 104958.0, 112399.0, 115638.0, 117415.0, 118571.0,      NAN,
        22533.0, 44484.0, 65691.0,  88435.0, 102044.0, 112672.0, 115973.0, 118359.0,      NAN,      NAN,
        23128.0, 51328.0, 81542.0,  98063.0, 113149.0, 121515.0, 124347.0,      NAN,      NAN,      NAN,
        25053.0, 57220.0, 84607.0, 104936.0, 117663.0, 126180.0,      NAN,      NAN,      NAN,      NAN,
        30136.0, 64767.0, 92288.0, 108835.0, 121326.0,      NAN,      NAN,      NAN,      NAN,      NAN,
        34764.0, 69125.0, 91354.0, 111987.0,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
        31803.0, 63471.0, 92439.0,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
        40559.0, 77667.0,     NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
        46285.0,     NAN,     NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,      NAN,
    ];
    MultiLineAutoDataset {
        personal_auto_paid: Triangle::new(10, 10, PERSONAL_AUTO_PAID.to_vec()),
        commercial_auto_paid: Triangle::new(10, 10, COMMERCIAL_AUTO_PAID.to_vec()),
    }
}

/// Returns the Berquist & Sherman (1977) 8×8 Medical Malpractice dataset (paid, incurred,
/// reported claim counts, and closed claim counts) from *Loss Reserve Adequacy Testing:
/// A Comprehensive, Systematic Approach*, PCAS LXIV.
#[must_use]
pub fn berquist_sherman_1977_medmal() -> BerquistShermanDataset {
    #[rustfmt::skip]
    const PAID: [f64; 64] = [
        125000.0,  406000.0, 1443000.0,  2986000.0,  4467000.0,  8179000.0, 12638000.0, 15815000.0,
         43000.0,  529000.0, 2016000.0,  3641000.0,  7523000.0, 14295000.0, 18983000.0,        NAN,
        295000.0, 1147000.0, 2479000.0,  5071000.0, 11399000.0, 17707000.0,        NAN,        NAN,
         50000.0,  786000.0, 3810000.0,  9771000.0, 18518000.0,        NAN,        NAN,        NAN,
        213000.0,  833000.0, 3599000.0, 11292000.0,        NAN,        NAN,        NAN,        NAN,
        172000.0, 1587000.0, 6267000.0,        NAN,        NAN,        NAN,        NAN,        NAN,
        210000.0, 1565000.0,       NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        209000.0,       NAN,       NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
    ];
    #[rustfmt::skip]
    const INCURRED: [f64; 64] = [
         2897000.0,  5160000.0, 10714000.0, 15228000.0, 16611000.0, 20899000.0, 22892000.0, 23506000.0,
         4828000.0, 10707000.0, 16907000.0, 22840000.0, 26211000.0, 31970000.0, 32216000.0,        NAN,
         5455000.0, 11941000.0, 20733000.0, 30928000.0, 42395000.0, 48377000.0,        NAN,        NAN,
         8732000.0, 18633000.0, 32143000.0, 57196000.0, 61163000.0,        NAN,        NAN,        NAN,
        11228000.0, 19967000.0, 50143000.0, 73733000.0,        NAN,        NAN,        NAN,        NAN,
         8706000.0, 33459000.0, 63477000.0,        NAN,        NAN,        NAN,        NAN,        NAN,
        12928000.0, 48904000.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        15791000.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
    ];
    #[rustfmt::skip]
    const REPORTED_COUNTS: [f64; 64] = [
         782.0,  912.0, 1157.0, 1500.0, 1414.0, 1256.0, 1189.0, 1097.0,
         665.0, 1006.0, 1304.0, 1605.0, 1535.0, 1365.0, 1311.0,    NAN,
         928.0, 1470.0, 1954.0, 2151.0, 1953.0, 1665.0,    NAN,    NAN,
        1049.0, 1629.0, 2074.0, 2284.0, 2183.0,    NAN,    NAN,    NAN,
        1109.0, 1448.0, 1659.0, 2216.0,    NAN,    NAN,    NAN,    NAN,
        1054.0, 1487.0, 1845.0,    NAN,    NAN,    NAN,    NAN,    NAN,
        1156.0, 1520.0,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,
        1211.0,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,
    ];
    #[rustfmt::skip]
    const CLOSED_COUNTS: [f64; 64] = [
        33.0,  72.0, 156.0, 294.0, 380.0, 491.0, 656.0, 738.0,
         5.0,  49.0, 155.0, 255.0, 440.0, 610.0, 772.0,   NAN,
        50.0, 141.0, 234.0, 352.0, 525.0, 609.0,   NAN,   NAN,
         6.0,  68.0, 246.0, 390.0, 661.0,   NAN,   NAN,   NAN,
        21.0,  60.0, 119.0, 339.0,   NAN,   NAN,   NAN,   NAN,
        21.0,  69.0, 182.0,   NAN,   NAN,   NAN,   NAN,   NAN,
        18.0,  48.0,   NAN,   NAN,   NAN,   NAN,   NAN,   NAN,
        15.0,   NAN,   NAN,   NAN,   NAN,   NAN,   NAN,   NAN,
    ];
    BerquistShermanDataset {
        paid: Triangle::new(8, 8, PAID.to_vec()),
        incurred: Triangle::new(8, 8, INCURRED.to_vec()),
        reported_counts: Triangle::new(8, 8, REPORTED_COUNTS.to_vec()),
        closed_counts: Triangle::new(8, 8, CLOSED_COUNTS.to_vec()),
    }
}

/// Returns the Friedland (2010) US Industry Auto 10×10 paid claims, reported claims,
/// and annual earned premium (*Estimating Unpaid Claims Using Basic Techniques*, CAS).
#[must_use]
pub fn friedland_us_industry_auto() -> FriedlandAutoDataset {
    #[rustfmt::skip]
    const PAID: [f64; 100] = [
        18539254.0, 33231039.0, 40062008.0, 43892039.0, 45896535.0, 46765422.0, 47221322.0, 47446877.0, 47555456.0, 47644187.0,
        20410193.0, 36090684.0, 43259402.0, 47159241.0, 49208532.0, 50162043.0, 50625757.0, 50878808.0, 51000534.0,        NAN,
        22120843.0, 38976014.0, 46389282.0, 50562385.0, 52735280.0, 53740101.0, 54284334.0, 54533225.0,        NAN,        NAN,
        22992259.0, 40096198.0, 47767835.0, 52093916.0, 54363436.0, 55378801.0, 55878421.0,        NAN,        NAN,        NAN,
        24092782.0, 41795313.0, 49903803.0, 54352884.0, 56754376.0, 57807215.0,        NAN,        NAN,        NAN,        NAN,
        24084451.0, 41399612.0, 49070332.0, 53584201.0, 55930654.0,        NAN,        NAN,        NAN,        NAN,        NAN,
        24369770.0, 41489863.0, 49236678.0, 53774672.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        25100697.0, 42702229.0, 50644994.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        25608776.0, 43606497.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        27229969.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
    ];
    #[rustfmt::skip]
    const REPORTED: [f64; 100] = [
        37017487.0, 43169009.0, 45568919.0, 46784558.0, 47337318.0, 47533264.0, 47634419.0, 47689655.0, 47724678.0, 47742304.0,
        38954484.0, 46045718.0, 48882924.0, 50219672.0, 50729292.0, 50926779.0, 51069285.0, 51163540.0, 51185767.0,        NAN,
        41155776.0, 49371478.0, 52358476.0, 53780322.0, 54303086.0, 54582950.0, 54742188.0, 54837929.0,        NAN,        NAN,
        42394069.0, 50584112.0, 53704296.0, 55150118.0, 55895583.0, 56156727.0, 56299562.0,        NAN,        NAN,        NAN,
        44755243.0, 52971643.0, 56102312.0, 57703851.0, 58363564.0, 58592712.0,        NAN,        NAN,        NAN,        NAN,
        45163102.0, 52497731.0, 55468551.0, 57015411.0, 57565344.0,        NAN,        NAN,        NAN,        NAN,        NAN,
        45417309.0, 52640322.0, 55553673.0, 56976657.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        46360869.0, 53790061.0, 56786410.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        46582684.0, 54641339.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
        48853563.0,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,        NAN,
    ];
    const EARNED_PREMIUM: [f64; 10] = [
        68574209.0, 68544981.0, 68907977.0, 72544955.0, 79228887.0, 86643542.0, 91763523.0,
        94115312.0, 95272279.0, 95176240.0,
    ];
    FriedlandAutoDataset {
        paid: Triangle::new(10, 10, PAID.to_vec()),
        reported: Triangle::new(10, 10, REPORTED.to_vec()),
        earned_premium: EARNED_PREMIUM.to_vec(),
    }
}

/// Returns the Taylor & Ashe (1983) / England & Verrall (1999, 2002) `GenIns` 10×10
/// cumulative paid loss triangle.
#[must_use]
pub fn genins() -> Triangle {
    #[rustfmt::skip]
    const DATA: [f64; 100] = [
        357848.0, 1124788.0, 1735330.0, 2218270.0, 2745596.0, 3319994.0, 3466336.0, 3606286.0, 3833515.0, 3901463.0,
        352118.0, 1236139.0, 2170033.0, 3353322.0, 3799067.0, 4120063.0, 4647867.0, 4914039.0, 5339085.0,       NAN,
        290507.0, 1292306.0, 2218525.0, 3235179.0, 3985995.0, 4132918.0, 4628910.0, 4909315.0,       NAN,       NAN,
        310608.0, 1418858.0, 2195047.0, 3757447.0, 4029929.0, 4381982.0, 4588268.0,       NAN,       NAN,       NAN,
        443160.0, 1136350.0, 2128333.0, 2897821.0, 3402672.0, 3873311.0,       NAN,       NAN,       NAN,       NAN,
        396132.0, 1333217.0, 2180715.0, 2985752.0, 3691712.0,       NAN,       NAN,       NAN,       NAN,       NAN,
        440832.0, 1288463.0, 2419861.0, 3483130.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
        359480.0, 1421128.0, 2864498.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
        376686.0, 1363294.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
        344014.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
    ];
    Triangle::new(10, 10, DATA.to_vec())
}

/// Returns the Merz & Wüthrich (2008) 9×9 cumulative paid loss triangle from
/// *Modelling the Claims Development Result for Solvency Purposes* (CAS E-Forum).
#[must_use]
pub fn mw2008() -> Triangle {
    #[rustfmt::skip]
    const DATA: [f64; 81] = [
        2202584.0, 3210449.0, 3468122.0, 3545070.0, 3621627.0, 3644636.0, 3669012.0, 3674511.0, 3678633.0,
        2350650.0, 3553023.0, 3783846.0, 3840067.0, 3865187.0, 3878744.0, 3898281.0, 3902425.0,       NAN,
        2321885.0, 3424190.0, 3700876.0, 3798198.0, 3854755.0, 3878993.0, 3898825.0,       NAN,       NAN,
        2171487.0, 3165274.0, 3395841.0, 3466453.0, 3515703.0, 3548422.0,       NAN,       NAN,       NAN,
        2140328.0, 3157079.0, 3399262.0, 3500520.0, 3585812.0,       NAN,       NAN,       NAN,       NAN,
        2290664.0, 3338197.0, 3550332.0, 3641036.0,       NAN,       NAN,       NAN,       NAN,       NAN,
        2148216.0, 3219775.0, 3428335.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
        2143728.0, 3158581.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
        2144738.0,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,       NAN,
    ];
    Triangle::new(9, 9, DATA.to_vec())
}

/// Returns the Quarg & Mack (2004) 7×7 cumulative paid and incurred triangles from the
/// original Munich Chain Ladder paper (*Blätter der DGVFM* / CAS E-Forum).
#[must_use]
pub fn quarg_mack_2004() -> PaidIncurredDataset {
    #[rustfmt::skip]
    const PAID: [f64; 49] = [
         576.0, 1804.0, 1970.0, 2024.0, 2074.0, 2102.0, 2131.0,
         866.0, 1948.0, 2162.0, 2232.0, 2284.0, 2348.0,    NAN,
        1412.0, 3758.0, 4252.0, 4416.0, 4494.0,    NAN,    NAN,
        2286.0, 5292.0, 5724.0, 5850.0,    NAN,    NAN,    NAN,
        1868.0, 3778.0, 4648.0,    NAN,    NAN,    NAN,    NAN,
        1442.0, 4010.0,    NAN,    NAN,    NAN,    NAN,    NAN,
        2044.0,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,
    ];
    #[rustfmt::skip]
    const INCURRED: [f64; 49] = [
         978.0, 2104.0, 2134.0, 2144.0, 2174.0, 2182.0, 2174.0,
        1844.0, 2552.0, 2466.0, 2480.0, 2508.0, 2454.0,    NAN,
        2904.0, 4354.0, 4698.0, 4600.0, 4644.0,    NAN,    NAN,
        3502.0, 5958.0, 6070.0, 6142.0,    NAN,    NAN,    NAN,
        2812.0, 4882.0, 4852.0,    NAN,    NAN,    NAN,    NAN,
        2642.0, 4406.0,    NAN,    NAN,    NAN,    NAN,    NAN,
        5022.0,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,
    ];
    PaidIncurredDataset {
        paid: Triangle::new(7, 7, PAID.to_vec()),
        incurred: Triangle::new(7, 7, INCURRED.to_vec()),
    }
}

/// Returns the Reinsurance Association of America (RAA, 1991) 10×10 Automatic Facultative
/// General Liability cumulative incurred triangle from Mack (1993), *ASTIN Bulletin* 23(2).
#[must_use]
pub fn raa() -> Triangle {
    #[rustfmt::skip]
    const DATA: [f64; 100] = [
        5012.0,  8269.0, 10907.0, 11805.0, 13539.0, 16181.0, 18009.0, 18608.0, 18662.0, 18834.0,
         106.0,  4285.0,  5396.0, 10666.0, 13782.0, 15599.0, 15496.0, 16169.0, 16704.0,     NAN,
        3410.0,  8992.0, 13873.0, 16141.0, 18735.0, 22214.0, 22863.0, 23466.0,     NAN,     NAN,
        5655.0, 11555.0, 15766.0, 21266.0, 23425.0, 26083.0, 27067.0,     NAN,     NAN,     NAN,
        1092.0,  9565.0, 15836.0, 22169.0, 25955.0, 26180.0,     NAN,     NAN,     NAN,     NAN,
        1513.0,  6445.0, 11702.0, 12935.0, 15852.0,     NAN,     NAN,     NAN,     NAN,     NAN,
         557.0,  4020.0, 10946.0, 12314.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
        1351.0,  6947.0, 13112.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
        3133.0,  5395.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
        2063.0,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
    ];
    Triangle::new(10, 10, DATA.to_vec())
}

/// Returns the Christofides (1990) `UKMotor` 7×7 cumulative paid motor claims triangle
/// (*Claims Reserving Manual*, Vol. 2, Institute of Actuaries).
#[must_use]
pub fn uk_motor() -> Triangle {
    #[rustfmt::skip]
    const DATA: [f64; 49] = [
        3511.0, 6726.0,  8992.0, 10704.0, 11763.0, 12350.0, 12690.0,
        4001.0, 7703.0,  9981.0, 11161.0, 12117.0, 12746.0,     NAN,
        4355.0, 8287.0, 10233.0, 11755.0, 12993.0,     NAN,     NAN,
        4295.0, 7750.0,  9773.0, 11093.0,     NAN,     NAN,     NAN,
        4150.0, 7897.0, 10217.0,     NAN,     NAN,     NAN,     NAN,
        5102.0, 9650.0,     NAN,     NAN,     NAN,     NAN,     NAN,
        6283.0,    NAN,     NAN,     NAN,     NAN,     NAN,     NAN,
    ];
    Triangle::new(7, 7, DATA.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn revalidate(t: &Triangle) {
        let checked = Triangle::try_new(t.n_origins(), t.n_devs(), t.data().to_vec());
        assert_eq!(checked.as_ref(), Ok(t));
        assert!(
            t.data()
                .iter()
                .all(|v| v.is_nan() || (*v >= 0.0 && v.is_finite()))
        );
    }

    fn assert_checksum(t: &Triangle, expected_observed_sum: f64, expected_latest_diag_sum: f64) {
        let observed_sum: f64 = t.data().iter().copied().filter(|v| !v.is_nan()).sum();
        let latest_diag_sum: f64 = t.latest_diagonal().into_iter().sum();
        assert_eq!(observed_sum, expected_observed_sum);
        assert_eq!(latest_diag_sum, expected_latest_diag_sum);
    }

    #[test]
    fn datasets_pass_try_new_validation() {
        revalidate(&abc());
        let auto = auto_multi_line();
        revalidate(&auto.personal_auto_paid);
        revalidate(&auto.commercial_auto_paid);
        let bs = berquist_sherman_1977_medmal();
        revalidate(&bs.paid);
        revalidate(&bs.incurred);
        revalidate(&bs.reported_counts);
        revalidate(&bs.closed_counts);
        let fr = friedland_us_industry_auto();
        revalidate(&fr.paid);
        revalidate(&fr.reported);
        assert_eq!(fr.earned_premium.len(), fr.paid.n_origins());
        assert!(fr.earned_premium.iter().all(|v| v.is_finite() && *v > 0.0));
        revalidate(&genins());
        revalidate(&mw2008());
        let qm = quarg_mack_2004();
        revalidate(&qm.paid);
        revalidate(&qm.incurred);
        revalidate(&raa());
        revalidate(&uk_motor());
    }

    #[test]
    fn datasets_match_reference_checksums() {
        assert_checksum(&abc(), 44_769_076.0, 10_221_194.0);
        let auto = auto_multi_line();
        assert_checksum(&auto.personal_auto_paid, 15_666_566.0, 3_290_539.0);
        assert_checksum(&auto.commercial_auto_paid, 4_480_077.0, 1_043_851.0);
        let bs = berquist_sherman_1977_medmal();
        assert_checksum(&bs.paid, 190_069_000.0, 90_356_000.0);
        assert_checksum(&bs.incurred, 939_618_000.0, 367_167_000.0);
        assert_checksum(&bs.reported_counts, 52_143.0, 13_048.0);
        assert_checksum(&bs.closed_counts, 9_280.0, 3_364.0);
        let fr = friedland_us_industry_auto();
        assert_checksum(&fr.paid, 2_411_501_431.0, 498_050_368.0);
        assert_checksum(&fr.reported, 2_796_498_095.0, 543_481_587.0);
        assert_eq!(fr.earned_premium.iter().sum::<f64>(), 820_771_905.0);
        assert_checksum(&genins(), 140_447_514.0, 34_358_090.0);
        assert_checksum(&mw2008(), 148_774_372.0, 30_986_807.0);
        let qm = quarg_mack_2004();
        assert_checksum(&qm.paid, 79_795.0, 25_525.0);
        assert_checksum(&qm.incurred, 95_682.0, 29_694.0);
        assert_checksum(&raa(), 707_622.0, 160_987.0);
        assert_checksum(&uk_motor(), 248_278.0, 75_672.0);
    }
}
