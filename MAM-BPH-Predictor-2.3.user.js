// ==UserScript==
// @name         MAM - BPH Predictor
// @namespace    https://github.com/
// @version      2.3
// @description  Predicts BPH for torrents. Waits for the table to load, adds a green refresh button.
// @author       luffy
// @match        https://www.myanonamouse.net/tor/browse.php*
// @grant        GM_addStyle
// @run-at       document-idle
// ==/UserScript==

(function() {
    'use strict';

    // --- Champion Gradient Boosting Model (Exported from Python) ---
    // PASTE THE CONTENTS OF YOUR 'bph_model.json' FILE HERE
    const MODEL_JSON = {
  "feature_names": [
    "log_file_number",
    "log_seeding",
    "log_total_size",
    "log_total_downloaded"
  ],
  "learning_rate": 0.2,
  "init": -0.11711422204552052,
  "trees": [
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        3.7479186058044434,
        -2.0,
        5.134915828704834,
        -2.0,
        -2.0
      ],
      "value": [
        -0.014054531003772935,
        -1.2820552098555837,
        0.40861236194683065,
        0.02871436051197126,
        0.546757089741325
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        3.7479186058044434,
        -2.0,
        5.134915828704834,
        -2.0,
        -2.0
      ],
      "value": [
        -0.06768697890608513,
        -1.2462968598532354,
        0.3251829814096316,
        0.022971488409577,
        0.43507806977328767
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        2.39949232339859,
        -2.0,
        5.134915828704834,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0016965379283529342,
        -1.2056720632520133,
        0.21076973124641066,
        -0.0013808235031031902,
        0.2991657957253748
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        3,
        2,
        -2,
        -2,
        -2
      ],
      "threshold": [
        8.475788116455078,
        4.640828847885132,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.04570127602089402,
        0.14832651600709734,
        -0.2583965061885806,
        0.23548144933474263,
        -1.1451920975128453
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        3.759544610977173,
        -2.0,
        5.650828838348389,
        -2.0,
        -2.0
      ],
      "value": [
        -0.02002811834179143,
        -0.6941516022154701,
        0.20467970961610152,
        0.11485158931484604,
        0.38433595021861244
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        3,
        -2,
        -2,
        -2
      ],
      "threshold": [
        6.559330463409424,
        3.9238812923431396,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.07175179566110991,
        0.18118017461832334,
        0.42534932811207,
        0.12885821315537765,
        -0.5483423517630995
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        3,
        -2,
        -2,
        -2
      ],
      "threshold": [
        7.43571400642395,
        3.758760452270508,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0032243457134433955,
        0.11402810278675403,
        0.34027946248965596,
        0.06554566856470362,
        -0.6676548872145621
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        1,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        4.652454853057861,
        4.16180419921875,
        -2.0,
        -2.0,
        2.841789960861206,
        -2.0,
        -2.0
      ],
      "value": [
        -0.000648663099946363,
        -0.2643605289601599,
        -0.027574063782307694,
        -0.5800758158639628,
        0.14135003390170708,
        0.198992551471502,
        0.07410043007027968
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        2,
        -2,
        -2,
        -2
      ],
      "threshold": [
        5.718561887741089,
        5.674531698226929,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.014174473266803298,
        0.09651571648122635,
        0.01589734743489107,
        0.3182162313586484,
        -0.34624504251089216
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        1,
        -2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        4.652454853057861,
        7.183417558670044,
        -2.0,
        -2.0,
        5.674531698226929,
        -2.0,
        -2.0
      ],
      "value": [
        -0.006200030391499227,
        -0.2518183714644945,
        -0.15477700483231008,
        -0.34885973809667886,
        0.09906497292549875,
        0.02033432414829855,
        0.204039171295099
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        1,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        5.134915828704834,
        3.086893081665039,
        -2.0,
        -2.0,
        2.841789960861206,
        -2.0,
        -2.0
      ],
      "value": [
        0.010150662922768436,
        -0.10834552013036397,
        0.01964642941634252,
        -0.23633746967707045,
        0.08914811829152336,
        0.1561645660104828,
        0.04127922706369518
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        3,
        2,
        -2,
        -2,
        -2
      ],
      "threshold": [
        8.475788116455078,
        5.674531698226929,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.001013566096344183,
        0.042101894797215926,
        0.007699955239838463,
        0.12466654973492183,
        -0.23182029654192907
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        2,
        3,
        -2,
        -2,
        -2
      ],
      "threshold": [
        5.674531698226929,
        6.005752325057983,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.009819395893409345,
        -0.027914397884592646,
        0.026921833876918086,
        -0.14855410775991623,
        0.16075457100541723
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        2,
        -2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        2.4414010047912598,
        5.356097459793091,
        -2.0,
        -2.0,
        5.156754016876221,
        -2.0,
        -2.0
      ],
      "value": [
        0.013481327317720221,
        0.1086535104738638,
        0.04940872621741292,
        0.18764655614913162,
        -0.03776523284328018,
        -0.13694712005946405,
        0.006315605919468216
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        3,
        -2,
        -2,
        -2
      ],
      "threshold": [
        6.116564035415649,
        3.758760452270508,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.01174272869434983,
        0.02204645390636299,
        0.10843339216562302,
        0.003534967136521558,
        -0.2032147634317225
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        3,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        4.652454853057861,
        5.479456901550293,
        -2.0,
        -2.0,
        2.4414010047912598,
        -2.0,
        -2.0
      ],
      "value": [
        -0.008587291937695881,
        -0.07265266929142294,
        -0.02097062317522412,
        -0.12433471540762175,
        0.034122959631455486,
        0.07623541286137621,
        0.004042635895797834
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        3,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        4.652454853057861,
        5.479456901550293,
        -2.0,
        -2.0,
        2.4414010047912598,
        -2.0,
        -2.0
      ],
      "value": [
        -0.010768186438126106,
        -0.06860294245032546,
        -0.01677649854017927,
        -0.1377048676638537,
        0.02037360526075047,
        0.06647704692487302,
        -0.00011681325663733749
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        1,
        -2,
        -2,
        3,
        -2,
        -2
      ],
      "threshold": [
        3.8389317989349365,
        1.9356005191802979,
        -2.0,
        -2.0,
        6.612736940383911,
        -2.0,
        -2.0
      ],
      "value": [
        -0.009165998285146831,
        0.0143712946740166,
        -0.03725287328137849,
        0.03157935065914829,
        -0.04447193772389198,
        -0.09381114215451936,
        -0.014868415065515539
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        2,
        -2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        5.674531698226929,
        4.652454853057861,
        -2.0,
        -2.0,
        6.097775220870972,
        -2.0,
        -2.0
      ],
      "value": [
        0.002156983345878805,
        -0.023844891736788446,
        -0.04991868765405745,
        0.002228904180480561,
        0.06282802520543572,
        0.10321959899361781,
        0.022436451417253644
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        2,
        1,
        -2,
        -2,
        -2
      ],
      "threshold": [
        5.674531698226929,
        5.388383150100708,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.0012717216053995846,
        -0.018804498230560327,
        -0.0019262381804046602,
        -0.09194362511456822,
        0.08157660094923924
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        3,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        3.91798734664917,
        -2.0,
        4.652454853057861,
        -2.0,
        -2.0
      ],
      "value": [
        0.0021549407545854563,
        0.08108281877428054,
        -0.011773508307713678,
        -0.06567517865885925,
        0.010685521005263645
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        0,
        3,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        2.4414010047912598,
        7.233936548233032,
        -2.0,
        -2.0,
        2.3410656452178955,
        -2.0,
        -2.0
      ],
      "value": [
        0.011852040946967549,
        0.04003084665606841,
        0.021685257663350072,
        0.07060682831059899,
        -0.006933829525766361,
        0.04858687926092599,
        -0.03469418391911254
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        2,
        -2,
        -2,
        3,
        -2,
        -2
      ],
      "threshold": [
        2.4414010047912598,
        5.356097459793091,
        -2.0,
        -2.0,
        6.612736940383911,
        -2.0,
        -2.0
      ],
      "value": [
        0.001617570002396348,
        0.03654372733190596,
        0.00940131297586307,
        0.07273361313996314,
        -0.017188822405801135,
        -0.03100816830986423,
        0.004922131040699817
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        2,
        -2,
        -2,
        -2
      ],
      "threshold": [
        5.718561887741089,
        5.674531698226929,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.006081501438642692,
        0.005339213791062596,
        -0.004857142886736975,
        0.03592828382446131,
        -0.051764362357463845
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        2,
        1,
        -2,
        -2,
        -2
      ],
      "threshold": [
        5.674531698226929,
        5.388383150100708,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0034180348425933843,
        -0.014648287140234046,
        -0.0059142168779461966,
        -0.0524959249434814,
        0.04150297434796926
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        3,
        -2,
        -2,
        0,
        -2,
        -2
      ],
      "threshold": [
        2.3937458992004395,
        3.993762254714966,
        -2.0,
        -2.0,
        3.246119976043701,
        -2.0,
        -2.0
      ],
      "value": [
        -0.00021503640453547634,
        0.0259964483679417,
        0.04890744353126578,
        0.008813201995448633,
        -0.014328912820484725,
        -0.0042153050399851635,
        -0.03051068526928402
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        3,
        2,
        -2,
        -2,
        -2
      ],
      "threshold": [
        7.456637144088745,
        4.652454853057861,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0024781947956341597,
        -0.01013419611137487,
        -0.06547840392520991,
        0.0026375441533562968,
        0.028145810467328676
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        3,
        3,
        -2,
        -2,
        -2
      ],
      "threshold": [
        7.033619165420532,
        3.993762254714966,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.004014552271501938,
        -0.0030728922875837544,
        0.026487011363452134,
        -0.01216824725713326,
        0.0441767381046732087
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        3,
        -2,
        0,
        -2,
        -2
      ],
      "threshold": [
        3.91798734664917,
        -2.0,
        2.2154083847999573,
        -2.0,
        -2.0
      ],
      "value": [
        -2.4415493530201975e-05,
        0.04238317013212648,
        -0.00750810707452844,
        0.011393853261018883,
        -0.024309849595014952
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        3,
        -2,
        0,
        -2,
        -2
      ],
      "threshold": [
        4.5789971351623535,
        -2.0,
        1.6661022305488586,
        -2.0,
        -2.0
      ],
      "value": [
        0.0007335753365919761,
        -0.022755226049723576,
        0.008563175798697161,
        -0.012615321547362788,
        0.019152424471727138
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        3,
        2,
        -2,
        -2,
        0,
        -2,
        -2
      ],
      "threshold": [
        6.005752325057983,
        5.401269912719727,
        -2.0,
        -2.0,
        2.6287477016448975,
        -2.0,
        -2.0
      ],
      "value": [
        0.0008327882080462632,
        0.014854557362634553,
        0.002770698981585721,
        0.03902227412473222,
        -0.020199865523836173,
        -0.007265311931016816,
        -0.04175745484520177
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        3.1142969131469727,
        -2.0,
        4.668637990951538,
        -2.0,
        -2.0
      ],
      "value": [
        0.002125470104413775,
        0.05486724314472532,
        -0.007181901608582379,
        -0.05404137239176895,
        0.0028594135592433134
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        0,
        -2,
        -2,
        -2
      ],
      "threshold": [
        6.116564035415649,
        3.5193917751312256,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.004600078130173736,
        0.0028359268380114397,
        -0.005327559859605741,
        0.03548987362848016,
        -0.026908093034729262
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        0,
        1,
        -2,
        -2,
        0,
        -2,
        -2
      ],
      "threshold": [
        2.5852420330047607,
        6.559330463409424,
        -2.0,
        -2.0,
        3.939267158508301,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0019931217750394172,
        0.013723907620724375,
        -0.006374096985712463,
        0.05391991683359806,
        -0.014852509462482521,
        -0.02758154128530533,
        0.019091575398378302
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        2.39949232339859,
        -2.0,
        5.781429052352905,
        -2.0,
        -2.0
      ],
      "value": [
        0.00603406555966003,
        0.0453108907675935,
        -0.000897138888798818,
        0.0056563417476324165,
        -0.031480048525477915
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        0,
        0,
        -2,
        -2,
        0,
        -2,
        -2
      ],
      "threshold": [
        3.1132683753967285,
        0.3465735912322998,
        -2.0,
        -2.0,
        3.6632328033447266,
        -2.0,
        -2.0
      ],
      "value": [
        -0.005635710978972275,
        0.002977195793248221,
        -0.023177795590495386,
        0.01011037526154193,
        -0.025732493447486765,
        -0.049833309945054936,
        -0.0016316769499185961
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        1,
        -2,
        -2,
        -2
      ],
      "threshold": [
        6.116564035415649,
        2.4414010047912598,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.0026208245181886546,
        0.0114524517588799,
        0.022578348193777093,
        0.0017172923783448577,
        -0.023874057203885087
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        2,
        -2,
        -2,
        3,
        -2,
        -2
      ],
      "threshold": [
        2.561982035636902,
        5.356097459793091,
        -2.0,
        -2.0,
        6.612736940383911,
        -2.0,
        -2.0
      ],
      "value": [
        -1.8985347960270848e-07,
        0.00859166627516321,
        -0.00018470451262771786,
        0.029069864780008708,
        -0.008592045982122414,
        -0.023951134904242517,
        0.01444658740105774
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        2,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        4.652454853057861,
        2.494828760623932,
        -2.0,
        -2.0,
        2.3937458992004395,
        -2.0,
        -2.0
      ],
      "value": [
        -0.000459613296898638,
        -0.019983975036775032,
        -0.006522096830469115,
        -0.03344585324308095,
        0.007907970305905532,
        0.01617769808060248,
        0.003313677097740559
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        0,
        3,
        -2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        2.2154083847999573,
        7.233936548233032,
        -2.0,
        -2.0,
        5.26384973526001,
        -2.0,
        -2.0
      ],
      "value": [
        0.0013394118778274483,
        0.014037361336030046,
        -0.0013633846295728002,
        0.03970527127870146,
        -0.007125887760974284,
        -0.029834948804670573,
        0.004228642760873862
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        0,
        -2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        6.116564035415649,
        1.7917594909667969,
        -2.0,
        -2.0,
        7.43571400642395,
        -2.0,
        -2.0
      ],
      "value": [
        0.0014844093498917062,
        0.007074237969590772,
        0.01833590860751927,
        0.0008177542818527179,
        -0.01155852409607278,
        -0.03136176724756631,
        0.008244719055420754
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        0,
        0,
        -2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        2.4414010047912598,
        0.3465735912322998,
        -2.0,
        -2.0,
        5.26384973526001,
        -2.0,
        -2.0
      ],
      "value": [
        -0.002094467513443739,
        0.007841008371705035,
        -0.01352678234014921,
        0.020661682798817582,
        -0.008718118103542921,
        -0.024402858138785392,
        -0.0008757480859216855
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        2,
        -2,
        1,
        -2,
        -2
      ],
      "threshold": [
        3.1142969131469727,
        -2.0,
        2.561982035636902,
        -2.0,
        -2.0
      ],
      "value": [
        0.001077892832770344,
        0.022493773590427923,
        -0.004276077356644051,
        0.005032507041401721,
        -0.013584661754689822
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        3,
        1,
        -2,
        -2,
        -2
      ],
      "threshold": [
        7.456637144088745,
        5.590959072113037,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        0.0006380536092399608,
        -0.003931085761582683,
        0.002167120122191335,
        -0.032389379885861436,
        0.026529843377234946
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        3,
        -2,
        -2,
        3,
        -2,
        -2
      ],
      "threshold": [
        2.3502402305603027,
        4.31810998916626,
        -2.0,
        -2.0,
        6.612736940383911,
        -2.0,
        -2.0
      ],
      "value": [
        0.0011317400639129353,
        0.009778313379543309,
        0.0008954847398245739,
        0.01644043485933236,
        -0.0035241071060418813,
        -0.011459471096839445,
        0.009172475279234222
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        1,
        0,
        -2,
        -2,
        -2
      ],
      "threshold": [
        6.116564035415649,
        3.5193917751312256,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0017011355180876265,
        0.00442628829673409,
        0.00015755678950336583,
        0.012963751311195537,
        -0.020083406962552775
      ]
    },
    {
      "children_left": [
        1,
        -1,
        3,
        -1,
        -1
      ],
      "children_right": [
        2,
        -1,
        4,
        -1,
        -1
      ],
      "feature": [
        1,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        1.7005987167358398,
        -2.0,
        5.26384973526001,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0026566164130012978,
        0.014831875919763223,
        -0.005742820942312684,
        -0.014742941181371828,
        0.0005572632250287173
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        2,
        2,
        -2,
        -2,
        3,
        -2,
        -2
      ],
      "threshold": [
        4.652454853057861,
        2.39949232339859,
        -2.0,
        -2.0,
        4.992764234542847,
        -2.0,
        -2.0
      ],
      "value": [
        0.00029873972800949363,
        -0.008981457265210352,
        0.00031215212809884707,
        -0.021372936456289283,
        0.005295768878204795,
        -0.0051625445254687595,
        0.011832214755500767
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        5,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        6,
        -1,
        -1
      ],
      "feature": [
        1,
        3,
        -2,
        -2,
        2,
        -2,
        -2
      ],
      "threshold": [
        2.3502402305603027,
        4.31810998916626,
        -2.0,
        -2.0,
        4.28997278213501,
        -2.0,
        -2.0
      ],
      "value": [
        -0.0007991490736571766,
        0.011856842005738524,
        0.006449736691843927,
        0.019066315757597985,
        -0.007613913501024092,
        -0.02548142621069312,
        -0.002253659688123383
      ]
    },
    {
      "children_left": [
        1,
        2,
        -1,
        -1,
        -1
      ],
      "children_right": [
        4,
        3,
        -1,
        -1,
        -1
      ],
      "feature": [
        3,
        2,
        -2,
        -2,
        -2
      ],
      "threshold": [
        6.612736940383911,
        4.652454853057861,
        -2.0,
        -2.0,
        -2.0
      ],
      "value": [
        -0.00032911155047008617,
        -0.003173158603339182,
        -0.021411935264502163,
        0.001386535561951563,
        0.008203029608137203
      ]
    }
  ]
};

    function isModelReady() {
        return MODEL_JSON && MODEL_JSON.trees && MODEL_JSON.trees.length > 0;
    }

    function parseSizeToMiB(textContent) {
        if (!textContent) return 0;
        const sizeMatch = textContent.match(/\[([\d.,]+)\s(KiB|MiB|GiB|TiB|KB|MB|GB|TB)\]/i);
        if (!sizeMatch) return 0;

        const size = parseFloat(sizeMatch[1].replace(/,/g, ''));
        const unit = sizeMatch[2].toUpperCase();

        switch (unit) {
            case 'TB': case 'TIB': return size * 1024 * 1024;
            case 'GB': case 'GIB': return size * 1024;
            case 'MB': case 'MIB': return size;
            case 'KB': case 'KIB': return size / 1024;
            default: return 0;
        }
    }

    function predictBPH(fileCount, seeders, totalSizeMiB, snatched) {
        const log_file_number = Math.log(Math.max(fileCount, 1));
        const log_seeding = Math.log(seeders + 1);
        const log_total_size = Math.log(Math.max(totalSizeMiB, 1e-9));
        const log_total_downloaded = Math.log(snatched + 1);

        const features = [log_file_number, log_seeding, log_total_size, log_total_downloaded];

        let predLogBph = MODEL_JSON.init;

        for (const tree of MODEL_JSON.trees) {
            let currentNodeIndex = 0;
            while (tree.children_left[currentNodeIndex] !== -1) {
                const featureIndex = tree.feature[currentNodeIndex];
                const threshold = tree.threshold[currentNodeIndex];
                currentNodeIndex = (features[featureIndex] <= threshold) ? tree.children_left[currentNodeIndex] : tree.children_right[currentNodeIndex];
            }
            const leafValue = tree.value[currentNodeIndex];
            predLogBph += leafValue * MODEL_JSON.learning_rate;
        }

        return Math.exp(predLogBph);
    }

    function processTorrentRows() {
        const torrentRows = document.querySelectorAll('.newTorTable tr[id^="tdr-"]');

        torrentRows.forEach(row => {
            if (row.querySelector('.bph-display')) return;

            try {
                const fileCountElem = row.querySelector('td:nth-child(5) > a');
                const sizeElem = row.querySelector('td:nth-child(5)');
                const seedersElem = row.querySelector('td:nth-child(7) > p:nth-child(1)');
                const snatchedElem = row.querySelector('td:nth-child(7) > p:nth-child(3)');

                if (!fileCountElem || !sizeElem || !seedersElem || !snatchedElem) return;

                const fileCount = parseInt(fileCountElem.textContent.replace(/,/g, ''), 10) || 0;
                const totalSize = parseSizeToMiB(sizeElem.innerText);
                const seeders = parseInt(seedersElem.textContent.replace(/,/g, ''), 10) || 0;
                const snatched = parseInt(snatchedElem.textContent.replace(/,/g, ''), 10) || 0;

                const bph = predictBPH(fileCount, seeders, totalSize, snatched);
                if (bph === null || isNaN(bph)) return;

                const bphDisplay = document.createElement('p');
                bphDisplay.className = 'bph-display';
                bphDisplay.innerHTML = `<strong title="Predicted Bonus Points / Hour (Champion Model v2)">[BPH: ${bph.toFixed(3)}]</strong>`;
                bphDisplay.style.cssText = "color: #800080; font-weight: bold; margin-top: 3px; margin-bottom: 0px;";

                snatchedElem.parentNode.appendChild(bphDisplay);

            } catch (error) {
                console.error('BPH Predictor: Error processing torrent row:', error, row);
            }
        });
    }

    function createRefreshButton() {
        const button = document.createElement('button');
        button.id = 'bph-refresh-button';
        button.innerHTML = '🔄 Recalculate BPH';
        document.body.appendChild(button);

        // Use GM_addStyle for cleaner CSS, including hover effects
        GM_addStyle(`
            #bph-refresh-button {
                position: fixed;
                bottom: 20px;
                right: 20px;
                z-index: 10000;
                padding: 10px 15px;
                background-color: #4CAF50 !important; /* Green */
                color: white !important;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                box-shadow: 0 2px 5px rgba(0,0,0,0.3);
                font-size: 14px;
                transition: background-color 0.2s;
            }
            #bph-refresh-button:hover {
                background-color: #45a049 !important;
            }
            #bph-refresh-button:disabled {
                background-color: #3a8a3d !important;
                cursor: default;
            }
        `);

        button.addEventListener('click', () => {
            button.innerHTML = 'Scanning...';
            button.disabled = true;

            setTimeout(() => {
                processTorrentRows();
                button.innerHTML = '🔄 Recalculate BPH';
                button.disabled = false;
            }, 50);
        });
    }


    if (!isModelReady()) {
        console.error("BPH Predictor: MODEL_JSON is empty! Please paste the model data from 'bph_model.json' into the script.");
        return;
    }

    createRefreshButton();

    const maxAttempts = 40;
    let attempts = 0;
    const startupInterval = setInterval(() => {
        const torrentTable = document.querySelector('.newTorTable');

        if (torrentTable) {
            clearInterval(startupInterval);
            console.log("BPH Predictor: Torrent table found. Performing initial scan.");
            processTorrentRows();

            const observer = new MutationObserver(() => {
                if (document.querySelector('.newTorTable tr[id^="tdr-"]:not(:has(.bph-display))')) {
                    processTorrentRows();
                }
            });

            const targetNode = document.getElementById('middle');
            if (targetNode) {
                observer.observe(targetNode, { childList: true, subtree: true });
            }

        } else if (attempts++ >= maxAttempts) {
            clearInterval(startupInterval);
            console.error("BPH Predictor: Could not find torrent table on the page after 10 seconds.");
        }
    }, 250);

})();
