"""
Verified public reference snippets for Task 2 (Grounded Answer Generation):
- Government Schemes: PM-KISAN, PMFBY, Soil Health Card (from official portals)
- ICAR / State Agricultural University (SAU) Package of Practices for major Hindi-belt crops
"""

REFERENCE_SNIPPETS = [
    {
        "id": "scheme_pmkisan",
        "source": "PM-KISAN Official Portal (pmkisan.gov.in)",
        "crop": "All",
        "category": "Government Schemes",
        "text": (
            "PM-KISAN (Pradhan Mantri Kisan Samman Nidhi): Eligible landholding farmer families "
            "receive Rs 6,000 per year in three equal installments of Rs 2,000 every four months "
            "via Direct Benefit Transfer (DBT) into Aadhaar-seeded bank accounts. Institutional "
            "landholders, income tax payers, serving/retired government employees (except Group D/MTS), "
            "and pensioners drawing Rs 10,000 or more per month are excluded. e-KYC and land seeding "
            "are mandatory on pmkisan.gov.in or via CSC."
        ),
    },
    {
        "id": "scheme_pmfby",
        "source": "PMFBY Official Portal (pmfby.gov.in)",
        "crop": "All",
        "category": "Government Schemes",
        "text": (
            "PMFBY (Pradhan Mantri Fasal Bima Yojana): Provides crop insurance against natural "
            "calamities, pests, and diseases from pre-sowing to post-harvest. Farmer premium share is "
            "capped at 2% of sum insured for Kharif crops, 1.5% for Rabi crops, and 5% for "
            "commercial/horticultural crops. Both loanee and non-loanee farmers (including tenant "
            "farmers) can enroll voluntarily using Aadhaar and land/sowing details. Crop loss must be "
            "intimated within 72 hours via the Krishi Rakshak app, helpline 14447, or bank/CSC."
        ),
    },
    {
        "id": "scheme_shc",
        "source": "Soil Health Card Scheme (soilhealth.dac.gov.in)",
        "crop": "All",
        "category": "Government Schemes",
        "text": (
            "Soil Health Card (SHC) Scheme: Issued once every 3 years to all farmers across India. "
            "Tests 12 soil parameters: macro-nutrients (N, P, K, S), micro-nutrients (Zn, Fe, Cu, Mn, B), "
            "and physical parameters (pH, EC, Organic Carbon). Provides crop-wise fertilizer and soil "
            "amendment dosage recommendations to improve soil fertility and reduce cultivation costs."
        ),
    },
    {
        "id": "pop_wheat_yellow_rust",
        "source": "ICAR-IIWBR Package of Practices (Wheat)",
        "crop": "Wheat",
        "category": "Plant Protection",
        "text": (
            "Wheat Yellow Rust (Pila Ratua / Stripe Rust): Appears as yellow stripes of pustules "
            "parallel to leaf veins in cool humid weather. Grow resistant varieties like HD-2967, "
            "HD-3086, DBW-187, or DBW-303. If disease appears in patches, spray Propiconazole 25 EC "
            "at 1 ml per litre of water (200 ml in 200 litres water per acre) during clear weather. "
            "Repeat after 15 days only if needed."
        ),
    },
    {
        "id": "pop_wheat_aphid",
        "source": "ICAR-IIWBR Package of Practices (Wheat)",
        "crop": "Wheat",
        "category": "Plant Protection",
        "text": (
            "Wheat Aphid (Chepa / Mahu): Nymphs and adults suck sap from earheads and leaves during "
            "February-March. Economic Threshold Level (ETL) is 10 aphids per earhead. Spray "
            "Imidacloprid 17.8 SL at 40 ml per acre or Thiamethoxam 25 WG at 20 g per acre in "
            "150-200 litres of water. Prefer border spraying first if infestation starts at field edges."
        ),
    },
    {
        "id": "pop_wheat_nutrient",
        "source": "ICAR / SAU Rabi Package of Practices (Wheat)",
        "crop": "Wheat",
        "category": "Nutrient Management",
        "text": (
            "Wheat Nutrient Management (Irrigated timely sown): Recommended dose is 120 kg N, "
            "60 kg P2O5, and 40 kg K2O per hectare. Apply full phosphorus and potash and one-third "
            "nitrogen as basal dose at sowing. Apply remaining nitrogen in two equal splits at first "
            "irrigation (CRI stage, 21 days after sowing) and second irrigation (40-45 DAS). Apply "
            "Zinc Sulphate 21% at 25 kg/ha if soil is zinc-deficient."
        ),
    },
    {
        "id": "pop_paddy_blb",
        "source": "ICAR-NRRI Package of Practices (Paddy/Rice)",
        "crop": "Paddy (Dhan)",
        "category": "Plant Protection",
        "text": (
            "Paddy Bacterial Leaf Blight (BLB / Jhulsa): Water-soaked yellowish stripes appear along "
            "leaf margins and dry out from tip downwards. Avoid excess nitrogenous fertilizer and "
            "drain standing water from the field. Spray Copper Oxychloride 50 WP at 500 g plus "
            "Streptocycline 15 g in 200 litres of water per acre."
        ),
    },
    {
        "id": "pop_paddy_bph",
        "source": "ICAR-NRRI Package of Practices (Paddy/Rice)",
        "crop": "Paddy (Dhan)",
        "category": "Plant Protection",
        "text": (
            "Paddy Brown Plant Hopper (BPH / Bhura Fudka): Causes 'hopper burn' patches in circular "
            "areas. Drain water from the field for 3-4 days and avoid excess urea. At ETL of 5-10 "
            "hoppers per hill, spray Pymetrozine 50 WG at 120 g per acre or Dinotefuran 20 SG at "
            "80 g per acre, directing the spray nozzle toward the base of the plants."
        ),
    },
    {
        "id": "pop_mustard_aphid",
        "source": "ICAR-DRMR Package of Practices (Mustard)",
        "crop": "Mustard",
        "category": "Plant Protection",
        "text": (
            "Mustard Aphid (Mahu / Chepa): Timely sowing (15-25 October) helps escape peak aphid "
            "damage. Set up yellow sticky traps at 10-12 per acre for monitoring. When 20-30% plants "
            "are infested (ETL 20-25 aphids per 10 cm top shoot), spray Imidacloprid 17.8 SL at "
            "0.5 ml per litre of water or Thiamethoxam 25 WG at 0.25 g per litre in the evening to "
            "protect honeybees."
        ),
    },
    {
        "id": "pop_potato_late_blight",
        "source": "ICAR-CPRI Package of Practices (Potato)",
        "crop": "Potato",
        "category": "Plant Protection",
        "text": (
            "Potato Late Blight (Pachheti Jhulsa): Dark water-soaked lesions on leaves with white "
            "fungal growth on the underside during cloudy, humid weather. Preventive spray: Mancozeb "
            "75 WP at 2 g per litre of water. If infection appears, spray Cymoxanil 8% + Mancozeb 64% WP "
            "at 2.5 g per litre of water (500 g in 200 litres per acre). Stop irrigation if severe."
        ),
    },
    {
        "id": "pop_chickpea_pod_borer",
        "source": "ICAR-IIPR Package of Practices (Chickpea/Gram)",
        "crop": "Gram",
        "category": "Plant Protection",
        "text": (
            "Chickpea Pod Borer (Chana Phali Chhedak / Helicoverpa): Install pheromone traps at 5 per "
            "acre and bird perches (T-shaped) at 15-20 per acre. At ETL of 1-2 larvae per metre row, "
            "spray Emamectin Benzoate 5 SG at 80 g per acre or Chlorantraniliprole 18.5 SC at 60 ml "
            "per acre in 200 litres of water."
        ),
    },
    {
        "id": "pop_tomato_leaf_curl",
        "source": "ICAR-IIHR Package of Practices (Tomato)",
        "crop": "Tomato",
        "category": "Plant Protection",
        "text": (
            "Tomato Leaf Curl Virus (Patta Marod): Transmitted by whitefly. Uproot and destroy "
            "infected plants early. Grow nursery under 40-mesh insect-proof net. Install yellow "
            "sticky traps at 10 per acre. To control whitefly vector, spray Imidacloprid 17.8 SL at "
            "0.4 ml per litre or Neem oil (Azadirachtin 1500 ppm) at 3 ml per litre of water."
        ),
    },
    {
        "id": "pop_sugarcane_red_rot",
        "source": "ICAR-IISR Package of Practices (Sugarcane)",
        "crop": "Sugarcane",
        "category": "Plant Protection",
        "text": (
            "Sugarcane Red Rot (Lal Sadan): Alcohol-like smell and red internal tissue with white "
            "transverse bands when stalk is split. No chemical cure once standing crop is infected; "
            "uproot and burn affected clumps, do not take ratoon from infected fields, use healthy "
            "seed setts treated with Carbendazim 50 WP (1 g/litre) for 15 minutes, and rotate crops."
        ),
    },
]
