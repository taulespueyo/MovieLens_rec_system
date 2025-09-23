
# -------------------------
# Libraries
# -------------------------
library(dplyr)
library(tidyr)
library(Matrix)
library(glmnet)
library(readr)
library(tidyr)
library(doParallel)
library(ggplot2)
library(knitr)

# -------------------------
# Helper: RMSE
# -------------------------
rmse <- function(pred, obs) sqrt(mean((obs - pred)^2))

# -------------------------
# 0) Read raw data
# -------------------------
edx_raw   <- readRDS("edx.rds")

#-------------------------
# Data Exploration
#-------------------------
#edx %>% summarize(n_users = n_distinct(userId), n_movies = n_distinct(movieId), n_ratings = n())
#ggplot(edx, aes(rating)) + geom_histogram(bins = 10)


#===============================================================================
# Linear model that considers user, movie and genre bias
#===============================================================================

#-------------------------
# 1)Data Preprocessing
#-------------------------
# Clean column names
colnames(edx_raw)   <- gsub("[^[:alnum:]_]", "_", colnames(edx_raw))


# Ensure IDs are character
edx_raw$userId   <- as.character(edx_raw$userId)
edx_raw$movieId  <- as.character(edx_raw$movieId)


# -------------------------
# 1a) Expand genres (wide dummy columns)
# -------------------------
expand_genres <- function(df) {
  df %>%
    mutate(genres = gsub("\\|", ",", genres)) %>%
    separate_rows(genres, sep = ",") %>%
    mutate(value = 1) %>%
    pivot_wider(names_from = genres, values_from = value, values_fill = 0)
}

edx_expanded   <- expand_genres(edx_raw)
write_rds(edx_expanded, "edx_expanded.rds")

# Take a small sample of 5 movies
sample_raw <- edx_raw %>% slice(1:5)

# Show the raw genres column
cat("Original edx_raw (sample):\n")
kable(sample_raw[, c("movieId", "title", "genres")])

# Apply expand_genres
sample_expanded <- expand_genres(sample_raw)

cat("\nExpanded edx (sample):\n")
kable(sample_expanded[, c("movieId", "title", sort(setdiff(colnames(sample_expanded), c("movieId","title"))))])

# Count how many movies have each genre
genre_counts <- edx_expanded %>%
  select(-userId, -movieId, -rating, -timestamp, -title) %>%  # only genre columns
  summarise(across(everything(), ~sum(.))) %>%
  pivot_longer(cols = everything(), names_to = "genre", values_to = "count")

# Plot
ggplot(genre_counts, aes(x = reorder(genre, -count), y = count, fill = genre)) +
  geom_bar(stat = "identity") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
  labs(title = "Number of Movies per Genre", x = "Genre", y = "Number of Movies") +
  guides(fill = "none")


# Identify genre columns
genre_cols <- setdiff(colnames(edx_expanded), c("userId","movieId","rating","timestamp","title"))

# -------------------------
# 1b) Global mean rating
# -------------------------
mu <- mean(edx_expanded$rating)

# -------------------------
# 1c) User/movie biases
# -------------------------
edx_bu <- edx_expanded %>%
  group_by(userId) %>%
  summarise(b_u = mean(rating - mu), .groups = "drop")

edx_bi <- edx_expanded %>%
  group_by(movieId) %>%
  summarise(b_i = mean(rating - mu), .groups = "drop")

# -------------------------
# 1d) Genre bias: Genre mean rating
# -------------------------
genre_means <- lapply(genre_cols, function(g) {
  m <- edx_expanded %>% filter(.data[[g]] == 1) %>% summarise(avg = mean(rating, na.rm = TRUE)) %>% pull(avg)
  if (length(m) == 0 || is.na(m)) m <- mu
  data.frame(genre = g, mean_rating = m)
}) %>% bind_rows()

cat("\nGenre_means (sample):\n")
kable(genre_means)


# -------------------------
# 1e) Genre bias: function for vectorized replacement with genre means
# -------------------------
replace_with_genre_means_vec <- function(df, genre_means, mu, genre_cols) {
  # add missing genre columns
  missing_cols <- setdiff(genre_cols, colnames(df))
  for (mc in missing_cols) df[[mc]] <- 0
  
  # vectorized multiplication: 0 → 0, 1 → mean rating
  for (g in genre_cols) {
    m <- genre_means$mean_rating[genre_means$genre == g]
    m <- ifelse(length(m) == 0 || is.na(m), mu, as.numeric(m[1]))
    df[[g]] <- df[[g]] * m
  }
  
  # row mean of genres ignoring zeros
  genre_matrix <- as.matrix(df[, genre_cols])
  genre_matrix[genre_matrix == 0] <- NA
  df$b_cGenre_rating <- rowMeans(genre_matrix, na.rm = TRUE)
  df$b_cGenre_rating[is.na(df$b_cGenre_rating)] <- mu
  df
}

# Apply function
edx_bG   <- replace_with_genre_means_vec(edx_expanded, genre_means, mu, genre_cols)

sample_bG <- edx_bG %>%
  filter(movieId %in% sample_raw$movieId, userId %in% sample_raw$userId)

cat("\nExpanded edx_bG (sample):\n")
kable(sample_bG[, 
                c("movieId", "userId", "rating", 
                  sort(setdiff(colnames(sample_bG), c("movieId","userId","rating"))))
])

# -------------------------
# 1f) Add user/movie biases
# -------------------------
add_biases <- function(df, edx_bu, edx_bi) {
  df %>%
    left_join(edx_bu, by = "userId") %>%
    left_join(edx_bi, by = "movieId") %>%
    mutate(
      b_u = replace_na(b_u, 0),
      b_i = replace_na(b_i, 0)
    )
}

edx_bias   <- add_biases(edx_bG, edx_bu, edx_bi)


# -------------------------
# 1g) Factorize IDs for glmnet model
# -------------------------
edx_bias$userId_factor   <- factor(edx_bias$userId, levels = unique(edx_bias$userId))
edx_bias$movieId_factor  <- factor(edx_bias$movieId, levels = unique(edx_bias$movieId))


# -------------------------
# 1h) Build predictor sparse matrices (high amount of data)
# -------------------------
predictor_cols <- c("userId_factor","movieId_factor","b_u","b_i","b_cGenre_rating")

Matrix_sparse <- sparse.model.matrix(~ . - 1, data = edx_bias[predictor_cols])


# -------------------------
# 2) Train/test split inside edx
# -------------------------
set.seed(42)
n <- nrow(Matrix_sparse)
train_idx <- sample(n, 0.8*n)
x_train <- Matrix_sparse[train_idx, ]
x_test  <- Matrix_sparse[-train_idx, ]
y_train <- edx_bias$rating[train_idx]
y_test  <- edx_bias$rating[-train_idx]

#-------------------------
# 3) Linear model parallelized
#-------------------------
# -------------------------
# 3a) Train glmnet with CV (parallel if possible)
# -------------------------

cl <- makeCluster(parallel::detectCores())
doParallel::registerDoParallel(cl)

cvfit <- cv.glmnet(x_train, y_train, alpha = 0.5, nfolds = 5, parallel = TRUE)
best_lambda <- cvfit$lambda.min
glmnet_model <- glmnet(x_train, y_train, alpha = 0.5, lambda = best_lambda)

stopCluster(cl)  # stop parallel cluster

# After fitting your linear model
saveRDS(glmnet_model, file = "glmnet_model.rds")


# -------------------------
# 4) Evaluation on edx test
# -------------------------
glmnet_pred_test  <- predict(glmnet_model, newx = x_test)

glmnet_mae_test <- mean(abs(y_test - glmnet_pred_test))
cat("glmnet edx test MAE :", round(glmnet_mae_test, 4), "\n")
cat("glmnet edx test RMSE:", rmse(as.numeric(glmnet_pred_test), y_test), "\n") # Internal RMSE: 0.8624846



#===============================================================================
# Matrix Factorization model that considers user and movie bias and latent factors
#===============================================================================

# -------------------------
# 1) Data Preprocessing
# -------------------------

edx <- readRDS("edx.rds")

# make sure IDs are characters
edx$userId <- as.character(edx$userId)
edx$movieId <- as.character(edx$movieId)

# -------------------------
# 1a) Factorize IDs for mf model
# -------------------------
edx$user_ind <- as.integer(factor(edx$userId))
edx$movie_ind <- as.integer(factor(edx$movieId))

n_users <- max(edx$user_ind)
n_movies <- max(edx$movie_ind)
mu <- mean(edx$rating)

user_levels <- levels(factor(edx$userId))
movie_levels <- levels(factor(edx$movieId))

# -------------------------
# 2) Train/test split
# -------------------------
set.seed(123)
idx <- sample(nrow(edx), 0.8 * nrow(edx))
mf_train <- edx[idx, ]
mf_test  <- edx[-idx, ]

# -------------------------
# 3) Matrix Factorization (no genre info)
# -------------------------
k <- 8          # latent dimensions
n_epochs <- 6
lr <- 0.007
reg <- 0.05

set.seed(42)
P <- matrix(rnorm(n_users * k, 0, 0.1), nrow = n_users)
Q <- matrix(rnorm(n_movies * k, 0, 0.1), nrow = n_movies)
b_u <- rep(0, n_users)
b_i <- rep(0, n_movies)

for (epoch in 1:n_epochs) {
  idx <- sample(nrow(mf_train))
  for (t in idx) {
    u <- mf_train$user_ind[t]
    i <- mf_train$movie_ind[t]
    r_ui <- mf_train$rating[t]
    
    # prediction
    pred <- mu + b_u[u] + b_i[i] + sum(P[u, ] * Q[i, ])
    err <- r_ui - pred
    
    # updates
    b_u[u] <- b_u[u] + lr * (err - reg * b_u[u])
    b_i[i] <- b_i[i] + lr * (err - reg * b_i[i])
    P[u, ] <- P[u, ] + lr * (err * Q[i, ] - reg * P[u, ])
    Q[i, ] <- Q[i, ] + lr * (err * P[u, ] - reg * Q[i, ])
  }
  
  
  preds <- mu + b_u[mf_train$user_ind] + b_i[mf_train$movie_ind] +
    rowSums(P[mf_train$user_ind, ] * Q[mf_train$movie_ind, ])
  mf_rmse <- sqrt(mean((mf_train$rating - preds)^2))
  cat(sprintf("Epoch %d: Train RMSE = %.4f\n", epoch, mf_rmse))
}

##------------------------------------------------------------------------------
## Visualization of a sample of the calculated / learned b_u, b_i, P and Q
# Use the same sample as already used before for visualization
sample_indices <- sample_raw %>%
  mutate(
    user_ind = match(userId, user_levels),
    movie_ind = match(movieId, movie_levels)
  )

sample_params <- sample_indices %>%
  rowwise() %>%
  mutate(
    b_u_val = b_u[user_ind],
    b_i_val = b_i[movie_ind],
    P_vec  = list(P[user_ind, ]),
    Q_vec  = list(Q[movie_ind, ])
  ) %>%
  ungroup() %>%
  select(movieId, userId, b_u_val, b_i_val, P_vec, Q_vec)

# --- Display in RMarkdown using kable ---
kable(sample_params)
##------------------------------------------------------------------------------


mf_model <- list(
  mu  = mu,
  b_u = b_u,
  b_i = b_i,
  P   = P,
  Q   = Q
)

saveRDS(mf_model, file = "mf_model.rds")

# -------------------------
# 4) Evaluation on edx test
# -------------------------
mf_test_preds <- mu + b_u[mf_test$user_ind] + b_i[mf_test$movie_ind] +
  rowSums(P[mf_test$user_ind, ] * Q[mf_test$movie_ind, ])
mf_rmse_test <- sqrt(mean((mf_test$rating - mf_test_preds)^2))
mf_mae_test  <- mean(abs(mf_test$rating - mf_test_preds))
cat("mf edx test RMSE:", round(mf_rmse_test, 4), "\n")
cat("mf edx test MAE :", round(mf_mae_test, 4), "\n")



# ------------------------------------------------------------------------------
# Final Holdout Evaluation (using the mf model)
# ------------------------------------------------------------------------------
final_raw <- readRDS("final_holdout_test.rds")
colnames(final_raw) <- gsub("[^[:alnum:]_]", "_", colnames(final_raw))
final_raw$userId  <- as.character(final_raw$userId)
final_raw$movieId <- as.character(final_raw$movieId)

final <- final_raw

# map users/movies using training levels
final$user_ind <- as.integer(factor(final$userId, levels = user_levels))
final$movie_ind <- as.integer(factor(final$movieId, levels = movie_levels))

# extend P/Q and biases with averages for new users/movies
max_u <- max(final$user_ind, na.rm = TRUE)
max_m <- max(final$movie_ind, na.rm = TRUE)

avg_P <- colMeans(P)
avg_Q <- colMeans(Q)
avg_b_u <- mean(b_u)
avg_b_i <- mean(b_i)

if (max_u > nrow(P)) {
  P <- rbind(P, matrix(rep(avg_P, max_u - nrow(P)), ncol = k, byrow = TRUE))
  b_u <- c(b_u, rep(avg_b_u, max_u - length(b_u)))
}
if (max_m > nrow(Q)) {
  Q <- rbind(Q, matrix(rep(avg_Q, max_m - nrow(Q)), ncol = k, byrow = TRUE))
  b_i <- c(b_i, rep(avg_b_i, max_m - length(b_i)))
}

# predictions
ui <- final$user_ind
mi <- final$movie_ind
preds_final <- mu + b_u[ui] + b_i[mi] +
  rowSums(P[ui, , drop = FALSE] * Q[mi, , drop = FALSE])

# evaluation
rmse_final <- sqrt(mean((final$rating - preds_final)^2, na.rm = TRUE))
mae_final  <- mean(abs(final$rating - preds_final), na.rm = TRUE)
cat("Final Holdout RMSE:", round(rmse_final, 4), "\n")
cat("Final Holdout MAE :", round(mae_final, 4), "\n")
