################################################################################
# Problem 2: Data Collection using LLM
# 17.806: Quantitative Research Methods IV
#
# This script:
# 1. Downloads historical newspaper PDFs
# 2. Converts them to images (PNG)
# 3. Uses OpenAI API to extract structured data about lynching coverage
# 4. Evaluates LLM performance against expert codings
# 5. Creates visualizations
#
# SETUP REQUIRED:
# 1. Set your OpenAI API key: Sys.setenv(OPENAI_API_KEY = "your-key-here")
# 2. Have historic_newspapers_url.csv and expert_codings.csv in working directory
################################################################################

# Set seed for reproducibility
set.seed(17806)

# Load required packages
library(httr)
library(jsonlite)
library(pdftools)
library(base64enc)
library(dplyr)
library(stringr)

################################################################################
# Configuration
################################################################################

# Check if API key is set
if (Sys.getenv("OPENAI_API_KEY") == "") {
  stop("Please set your OpenAI API key: Sys.setenv(OPENAI_API_KEY = 'OPENAI_API_KEY')")
}

OPENAI_API_KEY <- Sys.getenv("OPENAI_API_KEY")
OPENAI_API_URL <- "https://api.openai.com/v1/chat/completions"
MODEL <- "gpt-5-mini"  # Cost-effective model for this task

################################################################################
# Part (a): Download PDFs
################################################################################

cat("\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("PART (a): DOWNLOADING PDFs\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("\n")

# Read URLs
urls_df <- read.csv("historic_newspapers_url.csv", 
                    stringsAsFactors = FALSE)
urls_df$url <- str_trim(urls_df$url)

cat("Number of newspapers to download:", nrow(urls_df), "\n\n")

# Create directory for PDFs
if (!dir.exists("newspapers_pdf")) {
  dir.create("newspapers_pdf")
}

# Function to extract batch and file number from URL
extract_filename <- function(url) {
  # Extract batch identifier (e.g., "scu_chitlinstrut_ver01")
  batch_match <- str_match(url, "batch_([^/]+)/")
  batch <- ifelse(!is.na(batch_match[,2]), batch_match[,2], "unknown")
  
  # Extract file number (last 4 digits)
  file_match <- str_match(url, "/(\\d{4})\\.pdf$")
  file_num <- ifelse(!is.na(file_match[,2]), file_match[,2], "0000")
  
  filename <- paste0(batch, "_", file_num, ".pdf")
  return(filename)
}

# Download all PDFs
downloaded_files <- character(nrow(urls_df))

for (i in 1:nrow(urls_df)) {
  url <- urls_df$url[i]
  filename <- extract_filename(url)
  filepath <- file.path("newspapers_pdf", filename)
  
  cat("Downloading", i, "of", nrow(urls_df), ":", filename, "\n")
  
  tryCatch({
    download.file(url, filepath, mode = "wb", quiet = TRUE)
    downloaded_files[i] <- filepath
    Sys.sleep(0.5)  # Be respectful to the server
  }, error = function(e) {
    cat("  Error downloading:", conditionMessage(e), "\n")
    downloaded_files[i] <- NA
  })
}

# Filter out failed downloads
successful_downloads <- downloaded_files[!is.na(downloaded_files)]
cat("\nSuccessfully downloaded:", length(successful_downloads), "PDFs\n")

################################################################################
# Helper Functions for Image Conversion
################################################################################

pdf_to_png <- function(pdf_path) {
  # Convert PDF to PNG (first page only)
  # Returns path to PNG file
  
  png_path <- sub("\\.pdf$", ".png", pdf_path)
  
  tryCatch({
    # Convert PDF to image
    image <- pdf_render_page(pdf_path, page = 1, dpi = 150)
    png::writePNG(image, png_path)
    return(png_path)
  }, error = function(e) {
    cat("Error converting", pdf_path, ":", conditionMessage(e), "\n")
    return(NULL)
  })
}

png_to_base64 <- function(png_path) {
  # Convert PNG to base64 encoding for API
  
  tryCatch({
    base64_string <- base64encode(png_path)
    return(base64_string)
  }, error = function(e) {
    cat("Error encoding", png_path, ":", conditionMessage(e), "\n")
    return(NULL)
  })
}

################################################################################
# Part (b): Query OpenAI API for Structured Data
################################################################################

cat("\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("PART (b): QUERYING OPENAI API\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("\n")

# Prompt for the LLM
SYSTEM_PROMPT <- "You are a historical researcher analyzing newspaper coverage of lynching in the United States. Extract structured information from newspaper page images."

USER_PROMPT <- "Analyze this historical newspaper page about lynching. Return ONLY a JSON object with the following fields:

1. \"type\": Either \"specific_event\" if it discusses a specific lynching incident, or \"general\" if it discusses lynching in general terms
2. \"tone\": Either \"positive\", \"negative\", or \"neutral/mixed\" regarding how the newspaper discusses lynching
3. \"location\": If type is \"specific_event\", the location where the lynching occurred (city and/or state), otherwise null
4. \"victim_count\": If type is \"specific_event\", the number of victims mentioned, otherwise null
5. \"victim_names\": If type is \"specific_event\" and names are mentioned, list them as an array, otherwise null
6. \"accusation\": If type is \"specific_event\" and an accusation is mentioned, what the victim(s) were accused of, otherwise null

Return ONLY the JSON object, no other text or markdown formatting."

# Function to query OpenAI API
query_openai <- function(image_base64, max_retries = 3) {
  
  for (attempt in 1:max_retries) {
    
    tryCatch({
      
      response <- POST(
        url = OPENAI_API_URL,
        add_headers(
          "Authorization" = paste("Bearer", OPENAI_API_KEY),
          "Content-Type" = "application/json"
        ),
        body = toJSON(list(
          model = MODEL,
          messages = list(
            list(
              role = "system",
              content = SYSTEM_PROMPT
            ),
            list(
              role = "user",
              content = list(
                list(
                  type = "text",
                  text = USER_PROMPT
                ),
                list(
                  type = "image_url",
                  image_url = list(
                    url = paste0("data:image/png;base64,", image_base64)
                  )
                )
              )
            )
          ),
          max_tokens = 500,
          temperature = 0.1  # Low temperature for more consistent output
        ), auto_unbox = TRUE)
      )
      
      if (status_code(response) == 200) {
        result <- content(response, as = "parsed")
        message_content <- result$choices[[1]]$message$content
        
        # Parse JSON from response
        parsed_data <- fromJSON(message_content)
        return(parsed_data)
        
      } else {
        cat("API error (attempt", attempt, "):", status_code(response), "\n")
        if (attempt < max_retries) {
          Sys.sleep(2)  # Wait before retry
        }
      }
      
    }, error = function(e) {
      cat("Error querying API (attempt", attempt, "):", conditionMessage(e), "\n")
      if (attempt < max_retries) {
        Sys.sleep(2)
      }
    })
  }
  
  return(NULL)  # Failed after all retries
}

# Process all newspapers
llm_results <- list()

cat("Processing", length(successful_downloads), "newspapers...\n\n")

for (i in seq_along(successful_downloads)) {
  
  pdf_path <- successful_downloads[i]
  filename <- basename(pdf_path)
  
  cat("Processing", i, "of", length(successful_downloads), ":", filename, "\n")
  
  # Convert PDF to PNG
  png_path <- pdf_to_png(pdf_path)
  
  if (is.null(png_path)) {
    cat("  Skipping due to conversion error\n")
    next
  }
  
  # Convert PNG to base64
  image_base64 <- png_to_base64(png_path)
  
  if (is.null(image_base64)) {
    cat("  Skipping due to encoding error\n")
    next
  }
  
  # Query OpenAI
  result <- query_openai(image_base64)
  
  if (!is.null(result)) {
    result$filename <- filename
    result$pdf_path <- pdf_path
    llm_results[[length(llm_results) + 1]] <- result
    cat("  ✓ Success\n")
  } else {
    cat("  ✗ Failed after retries\n")
  }
  
  Sys.sleep(1)  # Rate limiting
}

cat("\nSuccessfully processed:", length(llm_results), "newspapers\n")

# Convert to dataframe
llm_df <- bind_rows(llm_results)

# Save results
write.csv(llm_df, "llm_newspaper_analysis.csv", row.names = FALSE)
cat("\nLLM results saved to: llm_newspaper_analysis.csv\n")

# Print results
cat("\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("LLM ANALYSIS RESULTS\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("\n")

print(llm_df)

################################################################################
# Part (c): Manual Evaluation
################################################################################

cat("\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("PART (c): MANUAL EVALUATION\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("\n")

cat("Please manually review at least 5 newspaper pages and compare to LLM output.\n")
cat("The PDF files are in the 'newspapers_pdf' directory.\n")
cat("The LLM classifications are in 'llm_newspaper_analysis.csv'.\n\n")

cat("For your write-up, discuss:\n")
cat("1. Did the LLM make any mistakes?\n")
cat("2. Are there systematic patterns in the errors?\n")
cat("3. Which variables are more error-prone?\n")
cat("4. Are any newspaper pages particularly ambiguous?\n\n")

################################################################################
# Part (d): Systematic Evaluation Against Expert Codings
################################################################################

cat("\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("PART (d): EVALUATION AGAINST EXPERT CODINGS\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("\n")

# Read expert codings
expert_df <- read.csv("/mnt/user-data/uploads/expert_codings-1.csv", 
                      stringsAsFactors = FALSE)
expert_df$filename <- str_trim(expert_df$filename)
expert_df$tone <- str_trim(expert_df$tone)

cat("Expert codings loaded:", nrow(expert_df), "newspapers\n\n")

# Merge LLM results with expert codings
comparison_df <- llm_df %>%
  inner_join(expert_df, by = "filename") %>%
  select(filename, llm_tone = tone.x, expert_tone = tone)

cat("Matched", nrow(comparison_df), "newspapers with expert codings\n\n")

# Function to calculate precision, recall, and F1
calculate_metrics <- function(llm_labels, expert_labels, target_class) {
  
  # True positives: LLM said target class AND expert said target class
  tp <- sum(llm_labels == target_class & expert_labels == target_class)
  
  # False positives: LLM said target class BUT expert said something else
  fp <- sum(llm_labels == target_class & expert_labels != target_class)
  
  # False negatives: LLM said something else BUT expert said target class
  fn <- sum(llm_labels != target_class & expert_labels == target_class)
  
  # Calculate metrics
  precision <- ifelse(tp + fp > 0, tp / (tp + fp), 0)
  recall <- ifelse(tp + fn > 0, tp / (tp + fn), 0)
  f1 <- ifelse(precision + recall > 0, 
               2 * (precision * recall) / (precision + recall), 
               0)
  
  return(data.frame(
    class = target_class,
    true_positives = tp,
    false_positives = fp,
    false_negatives = fn,
    precision = round(precision, 3),
    recall = round(recall, 3),
    f1_score = round(f1, 3)
  ))
}

# Calculate metrics for each tone category
tone_categories <- unique(c(comparison_df$llm_tone, comparison_df$expert_tone))
metrics_list <- lapply(tone_categories, function(cat) {
  calculate_metrics(comparison_df$llm_tone, comparison_df$expert_tone, cat)
})

metrics_df <- bind_rows(metrics_list)

cat("Performance Metrics by Tone Category:\n\n")
print(metrics_df)

# Save metrics
write.csv(metrics_df, "llm_performance_metrics.csv", row.names = FALSE)
cat("\nMetrics saved to: llm_performance_metrics.csv\n")

# Confusion matrix
cat("\n\nConfusion Matrix:\n")
confusion <- table(LLM = comparison_df$llm_tone, Expert = comparison_df$expert_tone)
print(confusion)

# Overall accuracy
accuracy <- sum(comparison_df$llm_tone == comparison_df$expert_tone) / nrow(comparison_df)
cat("\nOverall Accuracy:", round(accuracy, 3), "\n")

cat("\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("PROBLEM 2 COMPLETE\n")
cat("=", rep("=", 70), "\n", sep = "")
cat("\n")

cat("Output files:\n")
cat("1. llm_newspaper_analysis.csv - LLM classifications\n")
cat("2. llm_performance_metrics.csv - Performance metrics\n")
cat("3. newspapers_pdf/ - Downloaded PDF files\n")
cat("\nProceed to Part (e) for data visualization.\n")
