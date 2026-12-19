## model_tuning.R
## Tunes every model with cross-validation and saves the results to models/.
## This took my computer hours to run all of this, and I ran it a few times b/c I
## messed stuff up so all the results are saved.

library(tidyverse)
library(tidymodels)
tidymodels_prefer()

future::plan("multisession", workers = 2)

## ------------------------------data-------------------------------------------

net_load <- read_rds("data/processed/net_load_data.rds") %>%
  filter(!is.na(net_load)) %>%
  mutate(hour        = factor(hour),
         day_of_week = factor(day_of_week, ordered = FALSE),
         month       = factor(month, ordered = FALSE))

model_formula <- net_load ~ hour + day_of_week + month + year + holiday +
  demand_forecast + net_load_lag48 + net_load_lag168 + solar_lag48 + wind_lag48 +
  temp_fresno + temp_san_jose + temp_long_beach + temp_ontario + temp_san_diego +
  dew_fresno + dew_san_jose + dew_long_beach + dew_ontario + dew_san_diego +
  cloud_bakersfield + cloud_palmdale + wind_speed_bakersfield + wind_speed_palmdale

make_recipe <- function(train) {
  recipe(model_formula, data = train) %>%
    step_impute_linear(all_numeric_predictors(),
                       impute_with = imp_vars(hour, day_of_week, month, year)) %>%
    step_dummy(all_nominal_predictors()) %>%
    step_normalize(all_predictors())
}

## ------------------------------models-----------------------------------------

lm_model <- linear_reg() %>%
  set_engine("lm")

en_model <- linear_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet")

knn_model <- nearest_neighbor(neighbors = tune()) %>%
  set_engine("kknn") %>%
  set_mode("regression")

rf_model <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("regression")

bt_model <- boost_tree(trees = tune(), learn_rate = tune(), tree_depth = tune()) %>%
  set_engine("xgboost") %>%
  set_mode("regression")

en_grid  <- grid_regular(penalty(range = c(-3, 3)),
                         mixture(range = c(0, 1)),
                         levels = 10)
knn_grid <- grid_regular(neighbors(range = c(5, 45)),
                         levels = 5)
rf_grid  <- grid_regular(mtry(range = c(4, 32)),
                         trees(range = c(100, 300)),
                         min_n(range = c(5, 25)),
                         levels = c(mtry = 3, trees = 2, min_n = 2))
bt_grid  <- grid_regular(trees(range = c(500, 2000)),
                         learn_rate(range = c(-2, -0.5)),
                         tree_depth(range = c(4, 12)),
                         levels = c(trees = 4, learn_rate = 4, tree_depth = 3))

reg_metrics <- metric_set(rmse, rsq, mae)

## every tuning result stores a whole copy of the training data, which is 50MB,
## so that's a total of 500MB; thus this keeps the col structure but zero rows
## and takes up less space: 
lighten <- function(res) {
  res$splits <- map(res$splits, function(split) {
    split$data <- split$data[0, ]
    split
  })
  res
}

tune_everything <- function(rec, resamples, folder) {
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  wf <- function(model) workflow() %>% add_model(model) %>% add_recipe(rec)
  ctrl <- control_grid(save_pred = FALSE)

## Help to see if file exist so it doesn't pointless rerun which 
## I had issues with.
  done <- function(file) file.exists(file.path(folder, file))


  if (!done("lm.rds")) {
    set.seed(131)
    lm_res <- fit_resamples(wf(lm_model), resamples = resamples, metrics = reg_metrics)
    write_rds(lighten(lm_res), file.path(folder, "lm.rds"))
  }

  if (!done("elastic_net.rds")) {
    set.seed(131)
    en_res <- tune_grid(wf(en_model), resamples = resamples, grid = en_grid,
                        metrics = reg_metrics, control = ctrl)
    write_rds(lighten(en_res), file.path(folder, "elastic_net.rds"))
  }

  if (!done("boosted_trees.rds")) {
    set.seed(131)
    bt_res <- tune_grid(wf(bt_model), resamples = resamples, grid = bt_grid,
                        metrics = reg_metrics, control = ctrl)
    write_rds(lighten(bt_res), file.path(folder, "boosted_trees.rds"))
  }

  if (!done("random_forest.rds")) {
    set.seed(131)
    rf_res <- tune_grid(wf(rf_model), resamples = resamples, grid = rf_grid,
                        metrics = reg_metrics, control = ctrl)
    write_rds(lighten(rf_res), file.path(folder, "random_forest.rds"))
  }

  if (!done("knn.rds")) {
    set.seed(131)
    knn_res <- tune_grid(wf(knn_model), resamples = resamples, grid = knn_grid,
                         metrics = reg_metrics, control = ctrl)
    write_rds(lighten(knn_res), file.path(folder, "knn.rds"))
  }
}

##-----------------------------------Part 1: stratified k-fold------------------

set.seed(131)
net_split <- initial_split(net_load, prop = 0.75, strata = net_load)
net_train <- training(net_split)
net_test  <- testing(net_split)
net_folds <- vfold_cv(net_train, v = 5, strata = net_load)

write_rds(net_split$in_id, "models/train_rows.rds")   
tune_everything(make_recipe(net_train), net_folds, "models/kfold")

##----------------------------------Part 2: time-ordered folds------------------
ts_train <- net_load %>% filter(year <= 2024) %>% arrange(datetime_utc)
ts_test  <- net_load %>% filter(year == 2025) %>% arrange(datetime_utc)


ts_folds <- sliding_period(ts_train, index = local_date, period = "year",
                           lookback = Inf, assess_stop = 1, skip = 2)

tune_everything(make_recipe(ts_train), ts_folds, "models/time_ordered")

##-------------------------------------best version of each model (summary)-----

pick_best <- function(folder) {
  files <- c(elastic_net = "elastic_net.rds", knn = "knn.rds",
             random_forest = "random_forest.rds", boosted_trees = "boosted_trees.rds",
             lm = "lm.rds")
  map_dfr(names(files), function(m) {
    res <- read_rds(file.path(folder, files[[m]]))
    show_best(res, metric = "rmse", n = 1) %>% mutate(model = m)
  }) %>%
    arrange(mean)
}

best_kfold <- pick_best("models/kfold")
best_ts    <- pick_best("models/time_ordered")
write_rds(best_kfold, "models/best_kfold.rds")
write_rds(best_ts, "models/best_time_ordered.rds")

future::plan("sequential")
