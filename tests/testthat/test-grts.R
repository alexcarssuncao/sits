test_that("GRTS population, frame and addresses", {
    data_dir <- system.file("extdata/raster/classif", package = "sits")
    class_cube <- sits_cube(
        source = "MPC",
        collection = "SENTINEL-2-L2A",
        data_dir = data_dir,
        parse_info = c(
            "X1", "X2", "tile", "start_date", "end_date", "band", "version"
        ),
        bands = "class",
        labels = c(
            "1" = "ClearCut_Fire", "2" = "ClearCut_BareSoil",
            "3" = "ClearCut_Veg", "4" = "Forest"
        ),
        progress = FALSE
    )
    # population and inclusion probabilities
    samples_per_class <- c(ClearCut_Fire = 10, Forest = 50)
    population <- .grts_population(class_cube, samples_per_class)
    expect_equal(nrow(population), 2L)
    expect_equal(
        population[["pi"]],
        population[["n_samples"]] / population[["population_size"]]
    )
    # impossible designs
    expect_error(
        .grts_population(class_cube, c(Forest = 1e9)), "exceeds class"
    )
    expect_error(
        .grts_population(class_cube, c(Forest = 2.5)), "positive integer"
    )
    expect_error(
        .grts_population(class_cube, c(Unknown = 3)), "not present"
    )
    # global frame
    frame <- .grts_frame(class_cube, seed = 42L)
    expect_equal(frame[["crs"]], .conf("grts_common_crs"))
    expect_true(frame[["depth"]] >= 1L && frame[["depth"]] <= 26L)
    expect_true(frame[["terminal_level"]] <= frame[["depth"]])
    # addresses are deterministic, inside the tree and depend on the seed
    tile <- .tile(class_cube)
    tile_crs <- .tile_crs(tile)
    rast <- .raster_open_rast(.tile_path(tile))
    cells <- seq.int(1L, terra::ncell(rast), length.out = 5000L)
    xy <- .raster_xy_from_cell(rast, cells)
    address <- .grts_address(xy, tile_crs, frame)
    expect_identical(address, .grts_address(xy, tile_crs, frame))
    expect_false(anyNA(address))
    expect_true(all(address >= 0 & address < 4^frame[["depth"]]))
    other <- .grts_frame(class_cube, seed = 43L)
    expect_false(identical(address, .grts_address(xy, tile_crs, other)))
    # the child order is a permutation and is reproducible
    order <- C_grts_child_order(42, 3L, 17)
    expect_equal(sort(order), 0:3)
    expect_identical(order, C_grts_child_order(42, 3L, 17))
    # the same places in another crs get the same node (common frame)
    xy_geo <- .raster_project_xy(xy, from = tile_crs, to = "EPSG:4326")
    address_geo <- .grts_address(xy_geo, "EPSG:4326", frame)
    level <- 5L
    same <- .grts_node(address, frame, level) ==
        .grts_node(address_geo, frame, level)
    expect_true(mean(same) > 0.99)
    # ancestors are nested: a level-5 node is the parent of its level-8 node
    expect_equal(
        floor(.grts_node(address, frame, 8L) / 4^3L),
        .grts_node(address, frame, level)
    )
    # locality: consecutive addresses are closer than random pairs
    ord <- order(address)
    dist_sorted <- mean(sqrt(rowSums(diff(xy[ord, ])^2)))
    shuffled <- sample(nrow(xy))
    dist_random <- mean(sqrt(rowSums(diff(xy[shuffled, ])^2)))
    expect_true(dist_sorted < dist_random)
})

test_that("sits_stratified_sampling dispatches on method", {
    data_dir <- system.file("extdata/raster/classif", package = "sits")
    class_cube <- sits_cube(
        source = "MPC",
        collection = "SENTINEL-2-L2A",
        data_dir = data_dir,
        parse_info = c(
            "X1", "X2", "tile", "start_date", "end_date", "band", "version"
        ),
        bands = "class",
        labels = c(
            "1" = "ClearCut_Fire", "2" = "ClearCut_BareSoil",
            "3" = "ClearCut_Veg", "4" = "Forest"
        ),
        progress = FALSE
    )
    # default method is random
    samples <- sits_stratified_sampling(
        class_cube,
        samples_per_class = c(ClearCut_Fire = 5, Forest = 5),
        multicores = 1L, progress = FALSE, seed = 1L
    )
    expect_equal(nrow(samples), 10L)
    # invalid method
    expect_error(
        sits_stratified_sampling(
            class_cube, samples_per_class = 5, method = "other",
            progress = FALSE
        )
    )
    # grts reaches the skeleton: design checks run, pivotal part pending
    expect_error(
        sits_stratified_sampling(
            class_cube, samples_per_class = c(Forest = 1e9),
            multicores = 1L, progress = FALSE, method = "grts"
        ),
        "exceeds class"
    )
    expect_error(
        sits_stratified_sampling(
            class_cube, samples_per_class = c(Forest = 5),
            multicores = 1L, progress = FALSE, method = "grts", seed = 1L
        ),
        "under development"
    )
})
