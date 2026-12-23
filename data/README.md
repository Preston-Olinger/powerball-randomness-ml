# Data provenance

Data are retrieved from the New York State Gaming Commission's public [Powerball winning numbers dataset](https://data.ny.gov/Government-Finance/Lottery-Powerball-Winning-Numbers-Beginning-2010/d6yy-54nr).

Only main Powerball draws under the current 5/69 + 1/26 format (October 7, 2015 onward) are retained. Double Play is excluded. The end date is deliberately frozen at **December 21, 2026**, to prevent future-draw leakage. The pipeline validates draw dates and ball ranges and writes frozen copies to `data/raw/` and `data/processed/`.

Texas Lottery also offers a [historical download](https://www.texaslottery.com/export/sites/lottery/Games/Powerball/Winning_Numbers/download.html) for independent verification.
