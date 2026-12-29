#' @title GRTS sampling API
#' @name api_grts
#' @description Internal functions for GRTS (Generalized Random Tessellation
#' Stratified) sampling of class cubes. A randomized geographic quadtree
#' gives each pixel an address; pixels with close addresses are close in
#' space. The quadtree is never stored: it is defined by a global frame
#' (bbox, crs, depth, seed) that every worker receives.
#' @keywords internal
#' @noRd
NULL
#' @title Population and inclusion probabilities of each class
#' @name .grts_population
#' @param cube              Classified data cube (raster).
#' @param samples_per_class Named vector with the samples of each class.
#' @return A tibble with columns `class`, `population_size`, `n_samples` and
#'   `pi` (inclusion probability, equal for all pixels of a class).
#' @keywords internal
#' @noRd
.grts_population <- function(cube, samples_per_class) {
    # Number of valid pixels of each requested class in the whole cube
    population <- .cube_area_freq(cube) |>
        dplyr::filter(.data[["class"]] %in% names(samples_per_class)) |>
        dplyr::group_by(.data[["class"]]) |>
        dplyr::summarise(
            population_size = sum(.data[["count"]]),
            .groups = "drop"
        )
    # All requested classes must exist in the cube
    .check_that(
        all(names(samples_per_class) %in% population[["class"]]),
        msg = .conf("messages", "grts_classes_missing")
    )
    # Number of samples per class, in the order of the population
    n_samples <- unname(samples_per_class[population[["class"]]])
    .check_that(
        all(!is.na(n_samples)) && all(n_samples >= 1L) &&
            all(abs(n_samples - round(n_samples)) < 1e-8),
        msg = .conf("messages", "grts_samples_invalid")
    )
    population[["n_samples"]] <- round(n_samples)
    # Impossible designs: more samples than pixels
    .check_that(
        all(population[["n_samples"]] <= population[["population_size"]]),
        msg = .conf("messages", "grts_samples_exceed")
    )
    # Equal inclusion probabilities within each class
    population[["pi"]] <- population[["n_samples"]] /
        population[["population_size"]]
    population
}
#' @title Global GRTS frame
#' @name .grts_frame
#' @description Defines everything needed to compute comparable addresses in
#' any worker: common crs, square bounding region, depth and seed.
#' @param cube Classified data cube (raster).
#' @param seed Integer seed of the hierarchy (randomizes child orders).
#' @return A list with `crs`, `xmin`, `ymin`, `side`, `depth`,
#'   `terminal_level` and `seed`.
#' @keywords internal
#' @noRd
.grts_frame <- function(cube, seed) {
    .check_that(
        is.numeric(seed) && length(seed) == 1L && !is.na(seed) && seed >= 0,
        msg = .conf("messages", "grts_frame_seed")
    )
    crs <- .conf("grts_common_crs")
    n_edge <- .conf("grts_edge_points")
    # Extent and pixel size of each tile, expressed in the common crs
    tiles <- slider::slide(cube, function(tile) {
        bbox <- .tile_bbox(tile)
        tile_crs <- .tile_crs(tile)
        # Densify the edges: a straight edge is curved in another crs
        s <- seq(0, 1, length.out = n_edge)
        xs <- bbox[["xmin"]] + s * (bbox[["xmax"]] - bbox[["xmin"]])
        ys <- bbox[["ymin"]] + s * (bbox[["ymax"]] - bbox[["ymin"]])
        edge <- rbind(
            cbind(xs, bbox[["ymin"]]), cbind(xs, bbox[["ymax"]]),
            cbind(bbox[["xmin"]], ys), cbind(bbox[["xmax"]], ys)
        )
        edge <- .raster_project_xy(edge, from = tile_crs, to = crs)
        # Pixel size: project the tile center and one pixel step in x and y
        xc <- (bbox[["xmin"]] + bbox[["xmax"]]) / 2L
        yc <- (bbox[["ymin"]] + bbox[["ymax"]]) / 2L
        steps <- .raster_project_xy(
            cbind(
                c(xc, xc + .tile_xres(tile), xc),
                c(yc, yc, yc + .tile_yres(tile))
            ),
            from = tile_crs, to = crs
        )
        res <- min(
            sqrt(sum((steps[2L, ] - steps[1L, ])^2L)),
            sqrt(sum((steps[3L, ] - steps[1L, ])^2L))
        )
        list(
            xmin = min(edge[, 1L]), xmax = max(edge[, 1L]),
            ymin = min(edge[, 2L]), ymax = max(edge[, 2L]),
            res = res
        )
    })
    xmin <- min(purrr::map_dbl(tiles, "xmin"))
    xmax <- max(purrr::map_dbl(tiles, "xmax"))
    ymin <- min(purrr::map_dbl(tiles, "ymin"))
    ymax <- max(purrr::map_dbl(tiles, "ymax"))
    res <- min(purrr::map_dbl(tiles, "res"))
    # Square region (side = largest extent) with a small safety margin
    side <- max(xmax - xmin, ymax - ymin)
    margin <- side * .conf("grts_bbox_margin")
    side <- side + 2L * margin
    # Deepest level: cells of about one pixel, limited by double precision
    depth <- ceiling(log2(side / res))
    depth <- as.integer(min(max(depth, 1L), .conf("grts_max_depth")))
    terminal_level <- as.integer(
        max(depth - .conf("grts_terminal_offset"), 1L)
    )
    list(
        crs = crs,
        xmin = xmin - margin,
        ymin = ymin - margin,
        side = side,
        depth = depth,
        terminal_level = terminal_level,
        seed = as.integer(seed)
    )
}
#' @title GRTS address of points
#' @name .grts_address
#' @param xy       Matrix (n x 2) of x, y coordinates.
#' @param crs_from Coordinate reference system of `xy`.
#' @param frame    Global frame from `.grts_frame()`.
#' @return Numeric vector with the address of each point.
#' @keywords internal
#' @noRd
.grts_address <- function(xy, crs_from, frame) {
    # Pixels from different tiles must be compared in the same crs
    xy <- .raster_project_xy(xy, from = crs_from, to = frame[["crs"]])
    C_grts_address(
        x = xy[, 1L], y = xy[, 2L],
        xmin = frame[["xmin"]], ymin = frame[["ymin"]],
        side = frame[["side"]], depth = frame[["depth"]],
        seed = frame[["seed"]]
    )
}
#' @title Address of the ancestor node of an address at a given level
#' @name .grts_node
#' @param address Addresses from `.grts_address()`.
#' @param frame   Global frame from `.grts_frame()`.
#' @param level   Level of the ancestor (1 to depth). Default: terminal level.
#' @return Numeric vector with the address of the node at `level`.
#' @keywords internal
#' @noRd
.grts_node <- function(address, frame, level = frame[["terminal_level"]]) {
    # Dividing by a power of 2 is exact in doubles
    floor(address / 4^(frame[["depth"]] - level))
}
#' @title GRTS sampling of a classified cube
#' @name .samples_grts
#' @param cube              Classified data cube (raster).
#' @param samples_per_class Named vector with the samples of each class.
#' @param ...               Additional params passed to methods.
#' @param block             Block to be read into memory (raster cubes).
#' @return Points (sf) with columns `label`, `pi` and `geometry`.
#' @keywords internal
#' @noRd
.samples_grts <- function(cube, samples_per_class, ...) {
    UseMethod(".samples_grts", cube)
}
#' @export
.samples_grts.class_cube <- function(cube, samples_per_class, ...,
                                     block) {
    # Population, inclusion probabilities and impossible designs
    population <- .grts_population(cube, samples_per_class)
    # Global hierarchy shared by all workers; the seed is drawn from the
    # stream of the call (see .rng_enter() in sits_stratified_sampling())
    frame <- .grts_frame(
        cube = cube,
        seed = sample.int(.Machine[["integer.max"]], 1L)
    )
    # TODO (steps 3 and 4): address and bucket pixels in parallel, run the
    # pivotal competitions in each bucket and at the top of the tree
    stop(.conf("messages", "grts_not_implemented"), call. = FALSE)
}
