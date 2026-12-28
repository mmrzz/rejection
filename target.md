# Ride Outcome Prediction

## Problem Description

The goal of this project is to develop a machine learning model that predicts the final outcome of a ride at the moment a driver is assigned to it.

Each ride can have one of three possible outcomes:

- **`FINISHED`**: The ride is successfully completed.
- **`PASSENGER_CANCELED`**: The passenger cancels the ride after a driver has been assigned.
- **`DRIVER_CANCELED`**: The assigned driver cancels the ride.

The model is expected to learn patterns from historical ride data and predict the outcome of previously unseen rides.

## Dataset

The dataset consists of six CSV files:

- **`train.csv`**: 218,400 historical rides with known outcomes, covering August 29 to November 27, 2026.
- **`test.csv`**: 33,600 rides without known outcomes, covering November 28 to December 11, 2026.
- **`passenger_daily.csv`**: Historical passenger behavior associated with each training and testing ride, represented through 31 overlapping 30-day observation windows.
- **`driver_daily.csv`**: Historical driver behavior associated with each training and testing ride, also represented through 31 overlapping 30-day observation windows.
- **`sample_submission.csv`**: An example of the required prediction file format.
- **`data_dictionary.csv`**: Descriptions of the dataset columns and their meanings.

The available information includes ride time, origin and destination locations, price, estimated distance and duration, pickup ETA, assignment waiting time, driver response time, driver and passenger account information, dispatch characteristics, and previous request outcomes.

The passenger and driver history files provide additional behavioral information, including cancellation rates, average pickup times, response times, and offer acceptance rates.

All available features represent information known at the moment of driver assignment. No information from after that moment is included.

## Prediction Objective

The objective is to predict one of the three possible outcomes for every ride in `test.csv`.

The dataset is designed as a three-class classification problem. The training data provides labeled examples, while the test data is reserved for evaluating predictions on unseen rides.

## Evaluation Metric

Model performance is evaluated using **Macro F1 Score**.

The F1 score is calculated independently for each of the three outcome classes, and their arithmetic mean determines the final score. Consequently, all three classes have equal importance, regardless of their frequency in the dataset.

## Expected Output

The final result is a UTF-8 encoded CSV file containing exactly 33,600 predictions, with two columns:

- `ride_id`: The original ride identifier from `test.csv`.
- `target`: The predicted outcome (`FINISHED`, `PASSENGER_CANCELED`, or `DRIVER_CANCELED`).

Each test ride must appear exactly once, with its original identifier preserved.
