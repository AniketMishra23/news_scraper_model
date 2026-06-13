"""
Section-specific summarisation instructions.

Used in:
  dataset/generate_summaries.py  — prepended when generating bootstrap labels
  inference/summarize.py         — prepended at inference time (same format as training)

Keeping training and inference inputs identical ensures the model behaves
consistently at deployment.
"""

SECTION_PROMPTS: dict[str, str] = {
    "Crime": (
        "Start with who was charged, arrested, or convicted. "
        "Include the crime type, amount or scale of harm, location, "
        "current legal status (charged, convicted, sentenced), "
        "and what happens next such as trial date or sentencing."
    ),
    "Tech": (
        "Start with the company or product name. "
        "Include what was launched, announced, or discovered, "
        "key specs or numbers that matter, who is affected, "
        "and why it changes the industry or everyday users."
    ),
    "Politics": (
        "Start with the decision, vote, or political event. "
        "Include who made it or who is involved, where and when it happened, "
        "the reason or justification given, "
        "and the expected impact on policy, people, or the next election."
    ),
    "Business": (
        "Start with the single most important number or decision. "
        "Include which company or market it involves, "
        "the direct cause of the result, "
        "and the consequence for investors, workers, or consumers."
    ),
    "Science": (
        "Start with the discovery, finding, or breakthrough. "
        "Include who made the discovery and how, "
        "the scale or size of the finding, "
        "and why it is significant for humanity, health, or the planet."
    ),
    "Sport": (
        "Start with the result or key sporting event. "
        "Include the teams or athletes involved, "
        "one or two key stats or standout moments, "
        "and what the result means for standings, rankings, or the next match."
    ),
    "Entertainment": (
        "Start with the person, film, show, or project. "
        "Include what happened or was announced, "
        "audience or industry reaction where available, "
        "and any confirmed next steps such as release dates or upcoming appearances."
    ),
    "Lifestyle": (
        "Start with the topic or trend being covered. "
        "Include who it affects and why it is relevant now, "
        "the key finding, tip, or recommendation, "
        "and how it connects to everyday life in Australia."
    ),
    "World": (
        "Start with the country or region and the core event. "
        "Include who is involved and what triggered the situation, "
        "the current status on the ground, "
        "and the broader impact on the region, global relations, or affected civilians."
    ),
    "Health": (
        "Start with the health issue, finding, or policy change. "
        "Include who is affected and at what scale, "
        "what the finding or decision means in practical terms, "
        "and any action recommended for the public or government response."
    ),
    "Education": (
        "Start with the policy change, funding decision, or finding. "
        "Include which level of education is affected (school, TAFE, university), "
        "who it impacts and how, "
        "and when the change takes effect or what happens next."
    ),
    "Property": (
        "Start with the market movement, policy, or key figure. "
        "Include which city or region is affected, "
        "what is driving the change such as interest rates or supply, "
        "and what it means for buyers, renters, or investors in practical terms."
    ),
    "Environment": (
        "Start with the environmental event or policy decision. "
        "Include where it is happening and the scale of impact, "
        "who is responsible or responding, "
        "and what the short or long term consequence is for people or ecosystems."
    ),
    "Defence": (
        "Start with the military event, deal, or policy decision. "
        "Include which countries or forces are involved, "
        "the strategic reason behind it, "
        "and what it means for regional security or Australia's defence posture."
    ),
    "Travel": (
        "Start with the airline, route, or travel policy involved. "
        "Include what changed and when it takes effect, "
        "who is affected such as passengers or tourism operators, "
        "and any practical advice for travellers."
    ),
    "Immigration": (
        "Start with the visa type, policy change, or case. "
        "Include who is affected and how many people are impacted, "
        "the government's stated reason, "
        "and what it means practically for migrants, students, or employers."
    ),
    "Law": (
        "Start with the court ruling, legislation, or legal decision. "
        "Include which court or body made it, what it changes or establishes, "
        "who is affected, "
        "and whether it can be appealed or what the next legal step is."
    ),
    "Economy": (
        "Start with the economic indicator or macro event. "
        "Include the exact figure and how it compares to the previous period or forecast, "
        "what is driving the result, "
        "and what it means for households, businesses, or RBA decision making."
    ),
    "Arts": (
        "Start with the artwork, artist, or cultural event. "
        "Include what was announced, awarded, or opened, "
        "the significance within the arts community, "
        "and any details relevant to Australian audiences such as local exhibitions or funding."
    ),
    "Personal Finance": (
        "Start with the financial change, rule, or tip being covered. "
        "Include who it affects such as workers, retirees, or homeowners, "
        "the exact dollar impact or rule change where available, "
        "and what action a reader should consider taking."
    ),
}

DEFAULT_PROMPT = (
    "Write a clear, factual summary. "
    "Start with the most important fact. "
    "Include the key people or organisations involved, "
    "what happened, and why it matters."
)

# Keywords used to auto-classify articles that have no section label.
# More specific phrases first to avoid false positives.
SECTION_KEYWORDS: dict[str, list[str]] = {
    "Crime": [
        "murder", "homicide", "manslaughter", "serial killer",
        "arrested for", "charged with", "pleaded guilty", "not guilty",
        "prison sentence", "jail sentence", "convicted of",
        # bare "shooting" fires on film/photo shoots — require violent context
        "criminal charges", "criminal trial", "mass shooting",
        "fatal shooting", "shot dead", "shot and killed", "stabbing",
        "robbery", "drug bust", "drug trafficking", "human trafficking",
        "terrorist attack", "hostage", "kidnapping", "domestic violence",
        "fraud charges", "money laundering", "indicted", "extradited",
        "nsw police", "victoria police", "afp", "australian federal police",
    ],
    "Tech": [
        "artificial intelligence", "machine learning", "software",
        "startup", "google", "apple", "microsoft", "meta", "openai", "nvidia",
        "cybersecurity", "data breach", "hack", "electric vehicle", "tesla",
        "spacex", "smartphone", "iphone", "android", "chatgpt", "llm",
        "generative ai", "5g", "quantum computing", "silicon valley",
        "cloud computing", "robotics", "autonomous vehicle",
        "canva", "atlassian", "afterpay", "fintech", "nbn",
    ],
    "Health": [
        "health department", "hospital", "public health", "mental health",
        "vaccine", "clinical trial", "virus outbreak", "pandemic",
        "cancer treatment", "aged care", "medicare", "pharmaceutical",
        "gp shortage", "eating disorder", "suicide rate", "drug overdose",
        "obesity", "diabetes", "heart disease", "medical research",
        "tga", "health minister", "bulk billing",
    ],
    "Politics": [
        "election", "prime minister", "parliament", "congress", "senate",
        "government policy", "labour party", "trump", "vote", "ballot",
        "referendum", "legislation", "cabinet minister", "diplomat",
        "albanese", "dutton", "liberal party", "labor party", "the nationals",
        "federal budget", "federal government", "state government",
        "premier", "treasurer", "aukus", "asio",
    ],
    "Business": [
        "stock market", "shares", "economy", "inflation", "interest rate",
        "gdp", "recession", "investment", "quarterly earnings", "revenue",
        "profit", "merger", "acquisition", "ipo", "bankruptcy", "layoffs",
        "unemployment rate", "trade war", "tariff", "wall street", "nasdaq",
        "reserve bank", "rba", "asx", "australian dollar",
        "woolworths", "coles", "qantas", "bhp", "rio tinto",
    ],
    "Property": [
        "housing market", "property prices", "house prices", "home values",
        "rental prices", "rent increase", "auction clearance", "median price",
        "first home buyer", "negative gearing", "stamp duty",
        "housing affordability", "mortgage rate", "property developer",
        "rental crisis", "vacancy rate", "social housing", "public housing",
    ],
    "Environment": [
        "climate change", "carbon emissions", "net zero", "renewable energy",
        "solar", "wind farm", "great barrier reef", "coral bleaching",
        "bushfire", "flood damage", "drought", "water shortage",
        "endangered species", "deforestation", "plastic pollution",
        "environmental impact", "csiro", "murray-darling",
    ],
    "Science": [
        "scientists", "researchers found", "new study", "discovery",
        "nasa", "space mission", "species", "fossil", "genome", "dna",
        "astronomy", "black hole", "telescope", "earthquake",
        "volcanic eruption", "ocean temperature", "marine",
    ],
    "Sport": [
        "nrl", "afl", "cricket australia", "a-league", "super rugby",
        "state of origin", "grand final", "test match", "ashes",
        "australian open", "socceroos", "wallabies", "matildas",
        "nba", "nfl", "formula 1", "wimbledon", "grand slam",
        "tournament", "championship", "transfer fee",
    ],
    "Entertainment": [
        "box office", "oscar", "bafta", "emmy", "grammy",
        "celebrity", "actor", "actress", "album release", "concert tour",
        "netflix", "disney+", "hbo", "tv series", "film review",
        "aria awards", "aacta", "masterchef australia",
        # generic celebrity/music/film vocabulary — without these, most
        # entertainment articles score 0 here and fall through to other sections
        "singer", "musician", "rapper", "pop star", "frontman",
        "new single", "the album", "his album", "her album", "tour dates",
        "setlist", "headlining", "music festival", "premiere", "premiered",
        "red carpet", "biopic", "showrunner", "season finale",
        "streaming service", "the trailer", "co-star", "sitcom",
        "instagram story", "on stage", "sold-out show", "cancels show",
        "documentary", "filmmaker", "screenwriter", "the film", "the movie",
        "his fans", "her fans", "told fans", "concert", "billboard",
    ],
    "Education": [
        "school", "tafe", "university", "students", "teachers",
        "curriculum", "naplan", "atar", "hecs", "student debt",
        "education minister", "school funding", "childcare",
        "early childhood", "vocational training", "international students",
    ],
    "Defence": [
        "military", "defence force", "the army", "the navy", "air force",
        "aukus", "submarine", "troops", "airstrike", "missile",
        "nato", "pentagon", "department of defence", "arms deal",
        # bare "war"/"conflict" fire on figurative uses ("bidding war",
        # "culture war", "conflict in the plot") — require specific phrases
        "war zone", "war crimes", "at war with", "armed conflict",
        "conflict zone", "ceasefire", "peacekeeping", "warship",
        "battlefield", "invasion", "ground offensive", "drone strike",
    ],
    "Travel": [
        "airline", "airport", "flight", "qantas", "jetstar", "virgin australia",
        "tourism", "visa", "passport", "border", "travel ban",
        "hotel", "cruise", "holiday", "travel advisory",
    ],
    "Immigration": [
        "visa", "immigration", "asylum seeker", "refugee", "detention",
        "deportation", "citizenship", "permanent residency", "student visa",
        "skilled migration", "immigration minister", "home affairs",
        "border force", "migration program",
    ],
    "Law": [
        "court ruling", "high court", "federal court", "supreme court",
        "legislation", "law reform", "legal challenge", "appeal",
        "class action", "injunction", "legal ruling", "attorney general",
        "human rights commission", "aci", "legal aid",
    ],
    "Economy": [
        "gdp growth", "economic growth", "inflation rate", "cpi",
        "rba decision", "cash rate", "interest rate decision",
        "unemployment rate", "trade balance", "current account",
        "budget surplus", "budget deficit", "economic forecast",
        "recession", "stagflation",
    ],
    "Arts": [
        "art gallery", "museum", "exhibition", "theatre", "opera",
        "arts funding", "literature", "booker prize", "miles franklin",
        "film festival", "sydney festival", "melbourne festival",
        "indigenous art", "cultural heritage",
    ],
    "Personal Finance": [
        "superannuation", "super", "tax return", "tax cut", "tax rate",
        "cost of living", "wages", "pay rise", "minimum wage",
        "centrelink", "welfare payment", "family payment",
        "savings rate", "credit card", "buy now pay later",
    ],
    "Lifestyle": [
        "recipe", "restaurant", "travel guide", "mental health tips",
        "fitness", "workout", "diet", "parenting", "relationship",
        "fashion", "skincare", "wellness", "meditation",
        "public holiday", "school holidays",
    ],
    "World": [
        "ukraine", "russia", "israel", "gaza", "iran", "north korea",
        "middle east", "humanitarian crisis", "protest", "coup",
        "foreign minister", "bilateral talks", "un peacekeepers",
    ],
}

# Priority order for tie-breaking (more specific sections rank higher)
SECTION_PRIORITY = [
    "Crime", "Health", "Education", "Property", "Environment",
    "Defence", "Immigration", "Law", "Economy", "Arts", "Personal Finance",
    "Tech", "Politics", "Business", "Science", "Travel",
    "Sport", "Entertainment", "Lifestyle", "World",
]


def classify_section(title: str, text: str) -> str:
    """Classify an article into a section using keyword scoring."""
    combined = (title + " " + text).lower()
    scores = {
        section: sum(1 for kw in kws if kw in combined)
        for section, kws in SECTION_KEYWORDS.items()
        if section != "World"
    }
    best = max(scores.values(), default=0)
    if best == 0:
        return "World"
    for section in SECTION_PRIORITY:
        if scores.get(section, 0) == best:
            return section
    return "World"


def get_prompt(section: str) -> str:
    """Return the instruction prompt for a given section."""
    return SECTION_PROMPTS.get(section, DEFAULT_PROMPT)


def build_input(title: str, text: str, section: str) -> str:
    """
    Build the full input string fed to BART.
    Format kept identical between training and inference.

      Summarise as {Section} news: {instruction}
      Article: {title}. {text}
    """
    instruction = get_prompt(section)
    return (
        f"Summarise as {section} news: {instruction}\n\n"
        f"Article: {title}. {text}"
    )
