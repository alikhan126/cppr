"""Entry point for running cppr.data as a module.

This allows running the scraper with:
    python -m cppr.data.scraper [args]
    python -m cppr.data [args]  # defaults to scraper
"""

from cppr.data.scraper import main

if __name__ == "__main__":
    main()
