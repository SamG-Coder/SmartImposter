"""The biome survey's places (docs/BIOMES.md): one per biome on a road (the first 14), the second
survey's 32 (keys NNn_), and two extra deserts. key, name, latitude, longitude, heading."""

FIRST = [
    ("01_tropical_moist", "Braulio Carrillo, Costa Rica (Route 32)", 10.160, -83.970, 45),
    ("02_tropical_dry", "Yucatan, Mexico (near Chichen Itza)", 20.680, -88.570, 90),
    ("03_tropical_conifer", "Sierra Madre Occidental, Mexico (Hwy 40)", 23.730, -105.450, 250),
    ("04_temperate_broadleaf", "Steigerwald, Germany", 49.870, 10.480, 90),
    ("05_temperate_conifer", "Cascades, Washington (US-2)", 47.740, -121.100, 90),
    ("06_boreal", "Kainuu, Finland", 64.200, 27.700, 0),
    ("07_savanna", "Kruger, South Africa (H1-2)", -24.750, 31.750, 0),
    ("08_temperate_grassland", "Flint Hills, Kansas (K-177)", 38.430, -96.560, 0),
    ("09_flooded", "Everglades, Florida (Tamiami Trail)", 25.760, -80.820, 270),
    ("10_montane_grassland", "Altiplano, Peru (Juliaca road)", -15.020, -70.550, 315),
    ("11_tundra", "Arctic foothills, Alaska (Dalton Highway near Toolik)", 68.640, -149.570, 0),
    # (moved onto the A-397 in round 1: the first camera stood inside plants)
    ("12_mediterranean", "Serrania de Ronda, Spain (A-397)", 36.650, -5.070, 180),
    ("13_desert", "Sonoran Desert, Arizona (Saguaro West)", 32.250, -111.200, 0),
    ("14_mangroves", "Card Sound Road, Florida", 25.300, -80.390, 180),
]

EXTRA = [
    # (headings not recorded when the first stage was lost)
    ("15_mojave", "Mojave, California", 35.1, -115.4, 0),
    ("16_erg_chebbi", "Erg Chebbi, Morocco", 31.15, -4.02, 0),
]

SECOND = [
    ("15n_stony_sahara", "Stony Sahara near Zagora, Morocco", 30.2427, -5.9188, 300),
    ("16n_wadi_rum", "Wadi Rum, Jordan", 29.6304, 35.4929, 140),
    ("17n_red_centre", "Red Centre near Uluru, Australia", -25.2773, 130.9781, 260),
    ("18n_gobi", "Gobi near Dalanzadgad, Mongolia", 43.5859, 104.4649, 330),
    ("19n_great_basin", "Great Basin on US-50, Nevada", 39.4752, -117.0017, 200),
    ("20n_kalahari", "Kalahari on the Trans-Kalahari Highway, Botswana", -23.9255, 21.9721, 343),
    ("21n_atacama", "Atacama, Chile", -23.5018, -69.4045, 249),
    ("22n_mongolian_steppe_east_", "Mongolian steppe east of Ulaanbaatar", 47.5274, 107.0144, 340),
    ("23n_patagonian_steppe", "Patagonian steppe near El Calafate", -50.2797, -71.8785, 228),
    ("24n_larch_taiga", "Larch taiga near Yakutsk, Russia", 62.0897, 129.2064, 176),
    ("25n_canadian_shield", "Canadian Shield on NWT Highway 3 near Yellowknife", 62.5022, -114.7891, 53),
    ("26n_appalachian_forest", "Appalachian forest on Skyline Drive, Virginia", 38.4834, -78.4538, 110),
    ("27n_eucalypt_forest", "Eucalypt forest at Kinglake, Victoria, Australia", -37.5353, 145.318, 309),
    ("28n_mountain_forest", "Mountain forest at Nikko, Japan", 36.765, 139.4528, 272),
    ("29n_cerrado", "Cerrado, Chapada dos Veadeiros, Brazil", -14.1609, -47.773, 300),
    ("30n_kakadu", "Kakadu, Northern Territory, Australia", -12.906, 132.61, 222),
    ("31n_sahel_in_the_ferlo", "Sahel in the Ferlo, Senegal", 15.3598, -15.2975, 160),
    ("32n_serengeti_plains", "Serengeti plains near Naabi Hill, Tanzania", -2.8061, 34.9858, 235),
    ("33n_song_kul_and_the_tian_", "Song-Kul and the Tian Shan, Kyrgyzstan", 41.8739, 75.2537, 290),
    ("34n_iceland", "Iceland, inland of Geysir", 64.2974, -20.333, 290),
    ("35n_california_oak_savanna", "California oak savanna on CA-25", 36.4918, -121.0781, 52),
    ("36n_fynbos", "Fynbos on the Cape Peninsula, South Africa", -34.2738, 18.4561, 120),
    ("37n_mallee_in_north_west_v", "Mallee in north-west Victoria, Australia", -35.1657, 141.7548, 0),
    ("38n_caatinga", "Caatinga near Canudos, Bahia, Brazil", -9.9117, -39.0623, 336),
    ("41n_upper_engadin", "Upper Engadin, Swiss Alps", 46.4704, 9.9275, 244),
    ("42n_amazon_forest", "Amazon forest on BR-174 north of Manaus, Brazil", -2.5702, -60.0262, 90),
    ("43n_svalbard", "Svalbard near Longyearbyen", 78.1885, 15.8785, 60),
    ("45n_ladakh_high_plateau", "Ladakh high plateau, India", 33.2761, 78.0777, 230),
    ("47n_dry_deciduous_forest", "Dry deciduous forest at Tadoba, Maharashtra, India", 20.2589, 79.3481, 160),
    ("48n_shortgrass_prairie", "Shortgrass prairie, Pawnee National Grassland, Colorado", 40.8016, -103.9951, 60),
    ("51n_dovrefjell", "Dovrefjell, Norway", 62.1907, 9.5, 147),
    ("53n_valdivian_rainforest", "Valdivian rainforest at Puyehue, Chile", -40.731, -72.3122, 210),
]

ALL = FIRST + EXTRA + SECOND

# The views of each place: (name, height m, pitch deg). Street and air as the surveys took them;
# "high" looks down across the edge of the small plants' range (~330 m) from 1500 m.
VIEWS = {
    "street": (2.5, 0.0),
    "air": (250.0, -30.0),
    "high": (1500.0, -55.0),
}
