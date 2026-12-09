"""Hand-written aspect keyword lists.

Restaurant lists are only used for the keyword baseline on SemEval/MAMS.
Clothing lists drive the business analysis, because there is no labelled
aspect data for clothing reviews. They started from the strongest
negative-class terms of the TF-IDF model on the training split and were
extended by reading training reviews. Coverage is checked in
scripts/run_insights.py (share of negative reviews with no aspect hit).

Patterns are regexes matched on lowercased text with word boundaries.
"""

CLOTHING = {
    "fit": [r"fit(s|ted|ting)?", r"runs? (small|large|big|true)", r"too (tight|loose|snug|baggy|boxy|big|small|large)",
            r"tight", r"loose", r"snug", r"baggy", r"boxy", r"roomy", r"oversized", r"tts", r"true to size",
            r"size[sd]?", r"sizing", r"size (up|down)", r"sized (up|down)", r"shapeless", r"tent", r"flattering",
            r"unflattering", r"form fitting", r"petite", r"xx?s", r"xx?l",
            # added after the first coverage check (see reports/RESULTS.md, section 3)
            r"waist(band)?", r"hips?", r"bust", r"chest", r"shoulders?", r"sleeves?", r"arm ?holes?", r"arms?",
            r"thighs?", r"legs?", r"butt", r"rear", r"belly", r"stomach", r"figure", r"cut"],
    "length": [r"length", r"long", r"short", r"hem", r"inseam", r"cropped", r"hits? (at|below|above)", r"tall", r"torso"],
    "fabric": [r"fabric", r"material", r"cotton", r"linen", r"silk", r"polyester", r"rayon", r"wool", r"knit",
               r"thin", r"thick", r"sheer", r"see[- ]through", r"itchy", r"scratchy", r"stretch(y)?", r"lining", r"lined"],
    "quality": [r"quality", r"cheap(ly)?", r"well made", r"poorly made", r"construction", r"stitch(ing)?", r"seams?",
                r"fell apart", r"pilling", r"pilled", r"ripped", r"tore", r"holes?", r"snag(ged|s)?", r"unravel\w*", r"durable", r"wash(ed|ing)?", r"shrunk|shrank|shrink"],
    "color": [r"colou?rs?", r"shade", r"print", r"pattern", r"faded?", r"bright", r"muted", r"vibrant", r"washed out"],
    "style": [r"style", r"cute", r"beautiful", r"gorgeous", r"pretty", r"design", r"look(s|ed)?", r"elegant", r"frumpy",
              r"matronly", r"chic", r"classic", r"trendy", r"details?"],
    "comfort": [r"comfortable", r"comfy", r"uncomfortable", r"soft", r"cozy", r"breathable", r"warm"],
    "price": [r"price[ds]?", r"pricey", r"expensive", r"overpriced", r"worth", r"value", r"sale", r"cost", r"\$\d+", r"money"],
}

RESTAURANT_ENTITIES = {
    "FOOD": [r"food", r"dish(es)?", r"meal", r"pizza", r"sushi", r"pasta", r"chicken", r"steak", r"fish", r"salad",
             r"dessert", r"appetizers?", r"menu", r"flavou?r", r"taste", r"tasty", r"delicious", r"fresh", r"bland",
             r"portions?", r"entrees?", r"burger", r"rolls?", r"sauce", r"bread", r"cooked", r"spicy", r"noodles?",
             r"soup", r"rice", r"beef", r"pork", r"lamb", r"shrimp", r"tuna", r"salmon", r"cheese", r"dumplings?"],
    "DRINKS": [r"drinks?", r"wine", r"beer", r"cocktails?", r"sake", r"coffee", r"tea", r"martini", r"bar", r"margaritas?"],
    "SERVICE": [r"service", r"staff", r"waiter", r"waitress", r"server", r"host(ess)?", r"manager", r"rude", r"friendly",
                r"attentive", r"owner", r"bartender", r"waited", r"wait", r"served", r"reservations?"],
    "AMBIENCE": [r"ambi[ae]nce", r"atmosphere", r"decor", r"music", r"cozy", r"romantic", r"noisy", r"loud", r"room",
                 r"interior", r"vibe", r"setting", r"crowded", r"space", r"seating", r"lighting"],
    "LOCATION": [r"location", r"located", r"view", r"neighborhood", r"street", r"block", r"river", r"area"],
    "RESTAURANT": [r"place", r"restaurant", r"spot", r"recommend", r"go back", r"return", r"favorite", r"best",
                   r"worst", r"experience", r"overall", r"visit"],
}

PRICE_WORDS = [r"price[sd]?", r"pricey", r"expensive", r"cheap", r"overpriced", r"worth", r"value", r"\$\d+",
               r"cost", r"bill", r"reasonabl[ey]", r"affordable"]
OPTION_WORDS = [r"menu", r"selection", r"options?", r"variety", r"choices?", r"portions?", r"list", r"specials?",
                r"vegetarian", r"creative", r"size"]
MISC_WORDS = [r"reservations?", r"delivery", r"take ?out", r"open", r"hours", r"cash", r"brunch", r"lunch", r"dinner"]

# MAMS uses its own coarse inventory
MAMS = {
    "food": RESTAURANT_ENTITIES["FOOD"] + RESTAURANT_ENTITIES["DRINKS"],
    "service": [r"service", r"served", r"wait(ed|ing)?", r"slow", r"quick", r"fast", r"attentive"],
    "staff": [r"staff", r"waiter", r"waitress", r"server", r"host(ess)?", r"manager", r"bartender", r"owner",
              r"rude", r"friendly", r"chef"],
    "price": PRICE_WORDS,
    "ambience": RESTAURANT_ENTITIES["AMBIENCE"],
    "menu": [r"menu", r"selection", r"options?", r"variety", r"choices?", r"specials?", r"list"],
    "place": [r"place", r"restaurant", r"location", r"table", r"bar", r"room", r"seat(s|ing|ed)?", r"area", r"spot"],
    "miscellaneous": MISC_WORDS,
}
