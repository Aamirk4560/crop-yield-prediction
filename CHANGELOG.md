# Changelog

## First GitHub version

Changes from the original [Hugging Face Space](https://huggingface.co/spaces/aamirk4560/optimized-crop-yeilds-prediction):

- Added a real prediction model. Before, the yield was guessed by the language model.
- Fields are chosen by row, because most rows in the dataset have no ID.
- The app works right away with the sample data.
- Removed the API key from the code, and replaced the AI model that Groq has shut down.
- Added tests.
