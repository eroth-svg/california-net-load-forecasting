## data_cleaning.R, ran this file once only.

library(tidyverse)
library(readxl) #reads excel files
library(lubridate) #handles dates and times
library(timeDate) #gives U.S. holidays days. 

start_utc <- as.POSIXct("2019-01-01 00:00:00", tz = "UTC")
end_utc   <- as.POSIXct("2025-12-31 23:00:00", tz = "UTC")
lag_start <- start_utc - hours(168) #extra week of lag (explained in write up)

## ------------------------------grid data--------------------------------------


ciso_raw <- read_excel("data/raw/CISO.xlsx",
                       sheet = "Published Hourly Data",
                       guess_max = 100000)

ciso <- ciso_raw %>%
  select(datetime_utc    = `UTC time`,
         local_time      = `Local time`,
         local_date      = `Local date`,
         demand_forecast = `Demand forecast`,
         demand          = Demand,
         solar           = `NG: SUN`,
         wind            = `NG: WND`) %>%
  filter(datetime_utc >= lag_start, datetime_utc <= end_utc) %>%
  arrange(datetime_utc)

## Every UTC hour should only appear once (for some reason I don't know it was 
## on my part or the data sheet but I had issues with that)
stopifnot(!any(duplicated(ciso$datetime_utc)))
stopifnot(nrow(ciso) == length(seq(lag_start, end_utc, by = "hour")))

## Flagged bad values, they just were not reasonable/ possible
spike <- function(x, threshold) {
  up   <- x - lag(x)
  down <- x - lead(x)
  !is.na(up) & !is.na(down) & sign(up) == sign(down) &
    pmin(abs(up), abs(down)) > threshold
}

ciso <- ciso %>%
  mutate(flag_ratio = !is.na(demand) & !is.na(demand_forecast) &
                      demand < 0.7 * demand_forecast,
         demand     = if_else(flag_ratio, NA_real_, demand)) %>%
  mutate(flag_demand_spike = spike(demand, 3000),
         flag_solar_spike  = spike(solar, 3000),
         flag_wind_spike   = spike(wind, 1500),
         demand = if_else(flag_demand_spike, NA_real_, demand),
         solar  = if_else(flag_solar_spike,  NA_real_, solar),
         wind   = if_else(flag_wind_spike,   NA_real_, wind),
         net_load = demand - solar - wind)


ciso <- ciso %>%
  mutate(net_load_lag48  = lag(net_load, 48),
         net_load_lag168 = lag(net_load, 168),
         solar_lag48     = lag(solar, 48),
         wind_lag48      = lag(wind, 48))


holiday_names <- c("USNewYearsDay", "USMLKingsBirthday", "USPresidentsDay",
                   "USMemorialDay", "USJuneteenthNationalIndependenceDay",
                   "USIndependenceDay", "USLaborDay", "USColumbusDay",
                   "USVeteransDay", "USThanksgivingDay", "USChristmasDay")
holiday_dates <- map(holiday_names, ~ as.Date(holiday(2018:2025, .x))) %>%
  reduce(c)

## Juneteenth becomes a federal holiday in 2021, 
holiday_dates <- holiday_dates[!(format(holiday_dates, "%m-%d") == "06-19" &
                                 year(holiday_dates) < 2021)]

ciso <- ciso %>%
  mutate(local_date  = as.Date(local_date),
         hour        = hour(local_time),
         hour        = if_else(hour == 0, 24L, hour),
         day_of_week = wday(local_date, label = TRUE, abbr = TRUE),
         month       = month(local_date, label = TRUE, abbr = TRUE),
         year        = year(local_date),
         holiday     = as.integer(local_date %in% holiday_dates))

## ------------------------------weather data-----------------------------------

stations <- tribble(
  ~station_id,    ~station,
  "USW00093193",  "fresno",
  "USW00023293",  "san_jose",
  "USW00023129",  "long_beach",
  "USW00003102",  "ontario",
  "USW00023188",  "san_diego",
  "USW00023155",  "bakersfield",
  "USW00023182",  "palmdale"
)

weather_files <- list.files("data/raw/weather", pattern = "\\.psv$", full.names = TRUE)

read_station_file <- function(path) {
  read_delim(path, delim = "|", col_types = cols(.default = col_character()),
             progress = FALSE) %>%
    select(station_id = STATION, DATE, temperature, dew_point_temperature,
           wind_speed, sky_condition, any_of(paste0("sky_cover_summation_", 1:4)))
}

weather_raw <- map(weather_files, read_station_file) %>%
  list_rbind() %>%
  distinct()

## Sky cover in oktas (eighths of the sky covered: 0 = clear, 8 = overcast).

## sky_condition looks like "06;;"; the layer summaries look like "BKN:06;"
## thus we have the (?<=^|:)\\d{2} means right after the start of the text or 
## the colon and two decimal places
okta_from <- function(x) as.numeric(str_extract(x, "(?<=^|:)\\d{2}"))

weather <- weather_raw %>%
  mutate(obs_time  = ymd_hms(DATE, tz = "UTC"),
         temp_c    = as.numeric(temperature),
         dew_c     = as.numeric(dew_point_temperature),
         wind_ms   = as.numeric(wind_speed),
         sky1      = okta_from(sky_condition),
         sky2      = pmax(okta_from(sky_cover_summation_1),
                          okta_from(sky_cover_summation_2),
                          okta_from(sky_cover_summation_3),
                          okta_from(sky_cover_summation_4), na.rm = TRUE),
         cloud_okta = coalesce(sky1, sky2),
         cloud_okta = if_else(cloud_okta == 9, 8, cloud_okta)) %>%  # 9 = sky obscured
  # physically impossible values become NA (there was a 227 C reading at Fresno)
  mutate(temp_c     = if_else(between(temp_c, -20, 55), temp_c, NA_real_),
         dew_c      = if_else(between(dew_c, -40, 35) & dew_c <= temp_c + 0.5,
                              dew_c, NA_real_),
         wind_ms    = if_else(between(wind_ms, 0, 40), wind_ms, NA_real_),
         cloud_okta = if_else(between(cloud_okta, 0, 8), cloud_okta, NA_real_)) %>%
  left_join(stations, by = "station_id") %>%
  select(station, obs_time, temp_c, dew_c, wind_ms, cloud_okta)

stopifnot(!any(is.na(weather$station)))


weather_hourly <- weather %>%
  mutate(datetime_utc = round_date(obs_time, "hour"),
         minutes_off  = abs(as.numeric(difftime(obs_time, datetime_utc, units = "mins")))) %>%
  pivot_longer(c(temp_c, dew_c, wind_ms, cloud_okta),
               names_to = "variable", values_to = "value") %>%
  filter(!is.na(value)) %>%
  group_by(station, datetime_utc, variable) %>%
  slice_min(minutes_off, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  select(station, datetime_utc, variable, value)

weather_wide <- weather_hourly %>%
  mutate(value = case_when(variable %in% c("temp_c", "dew_c") ~ value * 9 / 5 + 32,
                           variable == "wind_ms" ~ value * 2.23694,
                           TRUE ~ value),
         variable = recode(variable, temp_c = "temp", dew_c = "dew",
                           wind_ms = "wind_speed", cloud_okta = "cloud")) %>%
  unite(name, variable, station) %>%
  pivot_wider(names_from = name, values_from = value)

# Keep temperature and dew point at the five load-center stations, and cloud
# cover and wind speed at the two supply-side stations.
weather_keep <- c(paste0("temp_", c("fresno", "san_jose", "long_beach", "ontario", "san_diego")),
                  paste0("dew_",  c("fresno", "san_jose", "long_beach", "ontario", "san_diego")),
                  paste0("cloud_", c("bakersfield", "palmdale")),
                  paste0("wind_speed_", c("bakersfield", "palmdale")))

weather_wide <- weather_wide %>% select(datetime_utc, all_of(weather_keep))

##------------------------------------combine-----------------------------------

## Joined onto the complete hourly grid, then isolated one hour temperature or dew
## point spikes (> 15 F away from both neighbors, e.g. 16 F in San Diego in May)
## are set to NA with the same spike() rule used for the grid data.
net_load_data <- ciso %>%
  filter(datetime_utc >= start_utc) %>%
  left_join(weather_wide, by = "datetime_utc") %>%
  mutate(across(c(starts_with("temp_"), starts_with("dew_")),
                ~ if_else(spike(.x, 15), NA_real_, .x))) %>%
  select(datetime_utc, local_date, hour, day_of_week, month, year, holiday,
         net_load, demand, solar, wind, demand_forecast,
         net_load_lag48, net_load_lag168, solar_lag48, wind_lag48,
         all_of(weather_keep))

stopifnot(nrow(net_load_data) == 61368)

write_csv(net_load_data %>%
            mutate(datetime_utc = format(datetime_utc, "%Y-%m-%dT%H:%M:%SZ")),
          "data/processed/net_load_data.csv")
write_rds(net_load_data, "data/processed/net_load_data.rds")


flag_counts <- ciso %>%
  filter(datetime_utc >= start_utc) %>%
  summarise(across(starts_with("flag_"), sum))
write_rds(flag_counts, "data/processed/flag_counts.rds")
