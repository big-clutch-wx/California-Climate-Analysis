"""Plain-language glossary for the Oscillations mode: what each index is and what each phase
tends to mean, with the California angle where it is reasonably established.
These are tendencies, not rules; the composites on the page show what actually happened."""

# group -> [(index name, what it is, [(phase label, meaning), ...])]
GLOSSARY = {
    "Tropical": [
        ("ENSO (ONI)",
         "Three-month average sea-surface temperature anomaly in the central equatorial Pacific (Niño 3.4). "
         "Phases here: El Niño at ONI ≥ +0.5 (strong at ≥ +1), La Niña at ≤ -0.5, Neutral between.",
         [("El Niño", "Warm tropical Pacific. The Pacific jet tends to extend and shift south, favouring a wetter "
                      "southern California and Southwest, most clearly in strong events; the Pacific Northwest "
                      "tends drier and milder."),
          ("La Niña", "Cool tropical Pacific. The storm track tends to run further north: wetter Pacific "
                      "Northwest, drier southern California and Southwest; northern California is mixed."),
          ("Neutral", "No consistent tilt. Individual winters vary a lot in every phase.")]),
        ("SOI",
         "Southern Oscillation Index: sea-level pressure at Tahiti minus Darwin. It is the atmosphere's side of ENSO "
         "and is noisy from day to day.",
         [("Negative", "El Niño-like: weaker trade winds, warm eastern tropical Pacific."),
          ("Positive", "La Niña-like: stronger trade winds, cool eastern tropical Pacific.")]),
        ("MJO (RMM)",
         "A pulse of tropical thunderstorms that travels east around the globe in 30-60 days, about one phase "
         "every 5 days. The phase is where the enhanced rain sits; the amplitude is how strong the signal is "
         "(below the minimum set in Settings counts as weak).",
         [("Phase 1", "Enhanced rain over Africa and the western Indian Ocean / Western Hemisphere."),
          ("Phases 2-3", "Enhanced rain over the Indian Ocean."),
          ("Phases 4-5", "Enhanced rain over the Maritime Continent (Indonesia)."),
          ("Phases 6-7", "Enhanced rain over the western Pacific."),
          ("Phase 8", "Enhanced rain returns toward the Western Hemisphere / Africa."),
          ("California", "The effect arrives about 1-2 weeks later, through changes in the Pacific jet and ridges. "
                         "It differs by month; the shaded phase diagram shows what each phase actually meant for "
                         "your chosen region.")]),
    ],
    "Stratosphere": [
        ("QBO (30 hPa) and QBO phase",
         "Equatorial stratospheric winds that alternate between westerly and easterly with a cycle of roughly "
         "28 months. The phase here combines the 30 hPa wind direction with whether the wind is strengthening or "
         "weakening (the shear between about 15 and 50 hPa), giving four classes.",
         [("Westerly", "Tends to go with a stronger, more stable polar vortex in winter."),
          ("Easterly", "Tends to go with a weaker, more disturbed polar vortex and more Arctic outbreaks."),
          ("Strengthening / weakening", "Where in its cycle the wind is; the next phase follows in order, "
                                       "which is why the phase label is the forward-looking part."),
          ("California", "The link to precipitation is weak and indirect. Check the composites before leaning "
                         "on it.")]),
    ],
    "Northern Hemisphere": [
        ("Arctic Oscillation (AO)",
         "Pressure pattern between the Arctic and the mid-latitudes.",
         [("Positive", "Low pressure over the Arctic and a strong polar vortex: cold air stays north and the "
                       "westerlies are strong and zonal."),
          ("Negative", "Weak vortex and high pressure over the Arctic: cold air spills south and blocking is more "
                       "common. In the West this can mean colder, more meridional patterns and cut-off lows."),
          ("California", "The direct link is modest and varies from winter to winter.")]),
        ("North Atlantic Oscillation (NAO)",
         "Pressure difference between the Icelandic Low and the Azores High.",
         [("Positive", "Strong Atlantic westerlies; mild across the eastern US and northern Europe."),
          ("Negative", "Blocking near Greenland; colder eastern US and northern Europe."),
          ("California", "Little direct effect. It correlates with the AO and can shape the downstream pattern.")]),
    ],
    "North Pacific": [
        ("Pacific-North American (PNA)",
         "A wave pattern of 500 hPa heights from the tropical Pacific across North America.",
         [("Positive", "Ridge over western North America and trough over the East (deeper Aleutian low). Storms "
                       "tend to go around the ridge: drier and milder in the Northwest and northern California, "
                       "colder in the East."),
          ("Negative", "Flatter flow with a stronger jet running into the West Coast, often wetter and cooler "
                       "in the Northwest.")]),
        ("East Pacific Oscillation (EPO, as defined here)",
         "500 hPa height anomaly over 20-35N minus 55-65N, 160-125W.",
         [("Positive", "Trough over Alaska: more zonal flow and milder air into North America."),
          ("Negative", "Ridge over Alaska: Arctic air drains into western and central North America, and "
                       "cut-off lows can dig toward California.")]),
        ("West Coast ridge",
         "500 hPa height anomaly over 35-50N, 130-115W.",
         [("Positive", "Ridge over the West Coast: dry and warm."),
          ("Negative", "Trough over the West Coast: cooler and wetter.")]),
        ("Gulf of Alaska heights",
         "500 hPa height anomaly over 45-60N, 160-135W.",
         [("Negative", "Deep Gulf of Alaska low: storms are aimed at the Pacific Northwest and northern "
                       "California, often with milder air."),
          ("Positive", "Ridge or block: storms are diverted, or troughs dig down the coast when the ridge sits "
                       "further west.")]),
        ("Aleutian heights",
         "500 hPa height anomaly over 45-60N, 170E-165W.",
         [("Positive", "Ridge or blocking near the Aleutians. With a low in the Gulf of Alaska it makes a "
                       "trough in the eastern Pacific that favours wetter, cooler California weather; the "
                       "difference between the two indices often matters more than either alone."),
          ("Negative", "Deep Aleutian low and a strong, extended jet.")]),
        ("West Pacific (WP)",
         "A north-south height see-saw between Kamchatka and the subtropical western Pacific; it tracks the "
         "strength and position of the western Pacific jet.",
         [("Positive / negative", "The effect on California is indirect and varies by season, so the composites "
                                  "are the better guide than a rule of thumb.")]),
    ],
    "Momentum / jet": [
        ("East Asian mountain torque",
         "The force the Tibetan Plateau and neighbouring mountains put on the atmosphere, estimated here from "
         "pressure and terrain (an approximation).",
         [("Positive", "Adds westerly momentum, and tends to be followed 3-10 days later by a stronger, extended "
                       "Pacific jet."),
          ("Negative", "Removes westerly momentum; a retracted jet tends to follow.")]),
        ("East Asian jet core",
         "250 hPa wind over 30-40N, 120-150E, off Japan.",
         [("Positive", "A strong jet over East Asia, which often precedes an extended Pacific jet."),
          ("Negative", "A weak jet over East Asia.")]),
        ("Pacific jet extension",
         "250 hPa wind over 25-40N, 170E-140W.",
         [("Positive", "Jet extended toward the West Coast: more storms reach California."),
          ("Negative", "Retracted jet: storms stay out to sea and ridging is more likely.")]),
        ("Pacific jet latitude",
         "Latitude of the strongest 250 hPa wind between 150E and 150W.",
         [("Negative", "Jet further south: the storm track reaches southern California."),
          ("Positive", "Jet further north: the Pacific Northwest and northern California are favoured.")]),
    ],
    "Pacific decadal": [
        ("PDO",
         "A North Pacific sea-surface temperature pattern that persists for years to decades.",
         [("Positive", "Warm along the North American coast and cool in the central North Pacific; ENSO-like, "
                       "with an El Niño-like tilt toward a wetter Southwest."),
          ("Negative", "The opposite pattern, with a La Niña-like tilt."),
          ("Why it matters", "It modulates ENSO: the effects tend to be stronger when the two agree.")]),
    ],
}

INTRO = ("Positive, negative and neutral come from the index's standardized value (positive at or above the "
         "threshold, negative at or below minus the threshold; set in Settings). What follows are typical "
         "tendencies for the Pacific and California in the cold season, not rules: the same phase can bring "
         "very different weather, and the composites and the regression elsewhere on this page show what "
         "actually happened for your selected region.")


def render(st):
    """Draw the glossary as tabs, one per group."""
    st.markdown(INTRO)
    tabs = st.tabs(list(GLOSSARY))
    for tab, group in zip(tabs, GLOSSARY):
        with tab:
            for name, what, phases in GLOSSARY[group]:
                st.markdown(f"**{name}** — {what}")
                st.markdown("\n".join(f"- **{lab}:** {txt}" for lab, txt in phases))
