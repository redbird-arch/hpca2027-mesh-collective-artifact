#pragma once

#include "../core/types.hpp"
#include "../engine/simulation_engine.hpp"
#include <vector>
#include <map>
#include <set>
#include <queue>
#include <array>
#include <string>
#include <optional>
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <cstdio>
#include <utility>

namespace meshsim {

// Direction enum for link orientation
enum class Direction {
    NORTH,  // row-1
    SOUTH,  // row+1
    WEST,   // col-1
    EAST    // col+1
};

// 2D Mesh Topology
// Creates a rows x cols grid of cards with bidirectional links between neighbors
class Mesh2DTopology {
public:
    Mesh2DTopology(SimulationEngine& engine, size_t rows, size_t cols)
        : rows_(rows), cols_(cols) {

        if (rows == 0 || cols == 0) {
            throw std::invalid_argument("Mesh dimensions must be positive");
        }

        // Create cards in a 2D grid
        cards_.resize(rows);
        for (size_t r = 0; r < rows; ++r) {
            cards_[r].resize(cols);
            for (size_t c = 0; c < cols; ++c) {
                cards_[r][c] = engine.createCard();
            }
        }

        // Create bidirectional links between neighbors
        // Each link knows its source and destination cards
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                ComponentId card_here = cards_[r][c];

                // East link (to right neighbor)
                if (c + 1 < cols) {
                    ComponentId card_east = cards_[r][c + 1];

                    // Link from (r,c) to (r,c+1) - EAST direction
                    ComponentId link_east = engine.createLink(card_here, card_east);
                    links_[{{r, c}, {r, c + 1}}] = link_east;
                    link_directions_[{r, c}][Direction::EAST] = link_east;

                    // Link from (r,c+1) to (r,c) - WEST direction
                    ComponentId link_west = engine.createLink(card_east, card_here);
                    links_[{{r, c + 1}, {r, c}}] = link_west;
                    link_directions_[{r, c + 1}][Direction::WEST] = link_west;
                }

                // South link (to bottom neighbor)
                if (r + 1 < rows) {
                    ComponentId card_south = cards_[r + 1][c];

                    // Link from (r,c) to (r+1,c) - SOUTH direction
                    ComponentId link_south = engine.createLink(card_here, card_south);
                    links_[{{r, c}, {r + 1, c}}] = link_south;
                    link_directions_[{r, c}][Direction::SOUTH] = link_south;

                    // Link from (r+1,c) to (r,c) - NORTH direction
                    ComponentId link_north = engine.createLink(card_south, card_here);
                    links_[{{r + 1, c}, {r, c}}] = link_north;
                    link_directions_[{r + 1, c}][Direction::NORTH] = link_north;
                }
            }
        }

        auto local_ids = engine.createDefaultLocalResourcesForCards(getAllCards());
        compute_resources_ = std::move(local_ids.compute_resources);
        memory_nodes_ = std::move(local_ids.memory_nodes);
    }

    // Get card at position (row, col)
    ComponentId getCard(size_t row, size_t col) const {
        if (row >= rows_ || col >= cols_) {
            throw std::out_of_range("Card position out of range");
        }
        return cards_[row][col];
    }

    // Get link from (from_row, from_col) to (to_row, to_col)
    ComponentId getLink(size_t from_row, size_t from_col,
                        size_t to_row, size_t to_col) const {
        auto key = std::make_pair(
            std::make_pair(from_row, from_col),
            std::make_pair(to_row, to_col)
        );
        auto it = links_.find(key);
        if (it == links_.end()) {
            throw std::out_of_range("Link not found between specified positions");
        }
        return it->second;
    }

    // Get link in a specific direction from a card
    ComponentId getLink(size_t row, size_t col, Direction dir) const {
        auto pos_it = link_directions_.find({row, col});
        if (pos_it == link_directions_.end()) {
            throw std::out_of_range("Position not found");
        }
        auto dir_it = pos_it->second.find(dir);
        if (dir_it == pos_it->second.end()) {
            throw std::out_of_range("No link in specified direction");
        }
        return dir_it->second;
    }

    // Check if a link exists in a direction
    bool hasLink(size_t row, size_t col, Direction dir) const {
        auto pos_it = link_directions_.find({row, col});
        if (pos_it == link_directions_.end()) {
            return false;
        }
        return pos_it->second.find(dir) != pos_it->second.end();
    }

    // Get all cards as 2D vector
    const std::vector<std::vector<ComponentId>>& getCards() const {
        return cards_;
    }

    // Get all cards as flat vector
    std::vector<ComponentId> getAllCards() const {
        std::vector<ComponentId> result;
        result.reserve(rows_ * cols_);
        for (const auto& row : cards_) {
            for (ComponentId card : row) {
                result.push_back(card);
            }
        }
        return result;
    }

    // Get all links as flat vector
    std::vector<ComponentId> getAllLinks() const {
        std::vector<ComponentId> result;
        result.reserve(links_.size());
        for (const auto& pair : links_) {
            result.push_back(pair.second);
        }
        return result;
    }

    const std::vector<ComponentId>& getAllComputeResources() const {
        return compute_resources_;
    }

    const std::vector<ComponentId>& getAllMemoryNodes() const {
        return memory_nodes_;
    }

    // Get dimensions
    size_t getRows() const { return rows_; }
    size_t getCols() const { return cols_; }
    size_t getNumCards() const { return rows_ * cols_; }
    size_t getNumLinks() const { return links_.size(); }
    size_t getNumComputeResources() const { return compute_resources_.size(); }
    size_t getNumMemoryNodes() const { return memory_nodes_.size(); }

    // ==================== Coordinate Conversion Utilities ====================

    // Convert flat index to (row, col) coordinates
    // Index follows row-major order: idx = row * cols + col
    inline std::pair<size_t, size_t> idxToCoord(size_t idx) const {
        if (idx >= rows_ * cols_) {
            throw std::out_of_range("Index out of range");
        }
        return {idx / cols_, idx % cols_};
    }

    // Convert (row, col) coordinates to flat index
    inline size_t coordToIdx(size_t row, size_t col) const {
        if (row >= rows_ || col >= cols_) {
            throw std::out_of_range("Coordinates out of range");
        }
        return row * cols_ + col;
    }

    // Get row from flat index
    inline size_t idxToRow(size_t idx) const {
        if (idx >= rows_ * cols_) {
            throw std::out_of_range("Index out of range");
        }
        return idx / cols_;
    }

    // Get column from flat index
    inline size_t idxToCol(size_t idx) const {
        if (idx >= rows_ * cols_) {
            throw std::out_of_range("Index out of range");
        }
        return idx % cols_;
    }

    // Get card ID from flat index (convenience wrapper)
    inline ComponentId getCardByIdx(size_t idx) const {
        auto [row, col] = idxToCoord(idx);
        return cards_[row][col];
    }

    // Get flat index from card ID (reverse lookup)
    inline size_t getIdxByCard(ComponentId card_id) const {
        for (size_t r = 0; r < rows_; ++r) {
            for (size_t c = 0; c < cols_; ++c) {
                if (cards_[r][c] == card_id) {
                    return coordToIdx(r, c);
                }
            }
        }
        throw std::out_of_range("Card ID not found in mesh");
    }

    // Get (row, col) from card ID
    inline std::pair<size_t, size_t> getCoordByCard(ComponentId card_id) const {
        for (size_t r = 0; r < rows_; ++r) {
            for (size_t c = 0; c < cols_; ++c) {
                if (cards_[r][c] == card_id) {
                    return {r, c};
                }
            }
        }
        throw std::out_of_range("Card ID not found in mesh");
    }

    // Check if flat index is valid
    inline bool isValidIdx(size_t idx) const {
        return idx < rows_ * cols_;
    }

    // Check if coordinates are valid
    inline bool isValidCoord(size_t row, size_t col) const {
        return row < rows_ && col < cols_;
    }

    // Get Manhattan distance between two positions
    inline size_t getManhattanDistance(size_t r1, size_t c1, size_t r2, size_t c2) const {
        return (r1 > r2 ? r1 - r2 : r2 - r1) + (c1 > c2 ? c1 - c2 : c2 - c1);
    }

    // Get Manhattan distance between two flat indices
    inline size_t getManhattanDistanceByIdx(size_t idx1, size_t idx2) const {
        auto [r1, c1] = idxToCoord(idx1);
        auto [r2, c2] = idxToCoord(idx2);
        return getManhattanDistance(r1, c1, r2, c2);
    }

    // Check if two positions are neighbors
    inline bool areNeighbors(size_t r1, size_t c1, size_t r2, size_t c2) const {
        return getManhattanDistance(r1, c1, r2, c2) == 1;
    }

    // Check if position is on the edge of the mesh
    inline bool isEdge(size_t row, size_t col) const {
        return row == 0 || row == rows_ - 1 || col == 0 || col == cols_ - 1;
    }

    // Check if position is a corner
    inline bool isCorner(size_t row, size_t col) const {
        return (row == 0 || row == rows_ - 1) && (col == 0 || col == cols_ - 1);
    }

    // Get number of neighbors for a position (2 for corners, 3 for edges, 4 for interior)
    inline size_t getNeighborCount(size_t row, size_t col) const {
        size_t count = 4;
        if (row == 0) count--;
        if (row == rows_ - 1) count--;
        if (col == 0) count--;
        if (col == cols_ - 1) count--;
        return count;
    }

    // ==================== XY Routing ====================

    // XY routing: first route horizontally (X/column), then vertically (Y/row)
    // Returns vector of link IDs from source to destination
    // Empty vector if src == dst
    std::vector<ComponentId> xyRoute(size_t src_idx, size_t dst_idx) const {
        std::vector<ComponentId> path;

        if (src_idx == dst_idx) {
            return path;  // Already at destination
        }

        auto [src_row, src_col] = idxToCoord(src_idx);
        auto [dst_row, dst_col] = idxToCoord(dst_idx);

        size_t cur_row = src_row;
        size_t cur_col = src_col;

        // Phase 1: Route horizontally (X direction) - EAST or WEST
        while (cur_col != dst_col) {
            if (cur_col < dst_col) {
                // Move EAST
                path.push_back(getLink(cur_row, cur_col, Direction::EAST));
                cur_col++;
            } else {
                // Move WEST
                path.push_back(getLink(cur_row, cur_col, Direction::WEST));
                cur_col--;
            }
        }

        // Phase 2: Route vertically (Y direction) - SOUTH or NORTH
        while (cur_row != dst_row) {
            if (cur_row < dst_row) {
                // Move SOUTH
                path.push_back(getLink(cur_row, cur_col, Direction::SOUTH));
                cur_row++;
            } else {
                // Move NORTH
                path.push_back(getLink(cur_row, cur_col, Direction::NORTH));
                cur_row--;
            }
        }

        return path;
    }

    // XY routing with coordinate inputs
    std::vector<ComponentId> xyRoute(size_t src_row, size_t src_col,
                                      size_t dst_row, size_t dst_col) const {
        return xyRoute(coordToIdx(src_row, src_col), coordToIdx(dst_row, dst_col));
    }

    // ==================== Fault Model ====================
    //
    // Faults only mark links unavailable for routing; the components still
    // exist in the engine. A failed *edge* fails both directed links. This
    // mirrors the Python Mesh2D fault model and is what fault-tolerant
    // routing (WFR, below) routes around. Default: no faults.

    // Mark a single directed link unavailable.
    void markLinkFailed(ComponentId link) { failed_links_.insert(link); }

    // Mark the physical link between two adjacent cards unavailable (both
    // directed links). Throws if the two cards are not mesh neighbors.
    void markEdgeFailed(size_t r1, size_t c1, size_t r2, size_t c2) {
        bool matched = false;
        for (auto [fr, fc, tr, tc] : std::array<std::array<size_t, 4>, 2>{{
                 {{r1, c1, r2, c2}}, {{r2, c2, r1, c1}}}}) {
            auto key = std::make_pair(std::make_pair(fr, fc), std::make_pair(tr, tc));
            auto it = links_.find(key);
            if (it != links_.end()) {
                failed_links_.insert(it->second);
                matched = true;
            }
        }
        if (!matched) {
            throw std::invalid_argument("markEdgeFailed: cards are not adjacent");
        }
    }

    void clearFaults() { failed_links_.clear(); }
    bool hasFaults() const { return !failed_links_.empty(); }
    bool isLinkAvailable(ComponentId link) const {
        return failed_links_.find(link) == failed_links_.end();
    }
    const std::set<ComponentId>& getFailedLinks() const { return failed_links_; }

    // ==================== Fault-tolerant (Wild-First / Sandwich) Routing ====================
    //
    // Wild-First Routing (WFR) per NSDI'24 libtpunet section 4.2: a packet may
    // take at most one "wild" hop per dimension before reverting to DOR. The
    // "sandwich rule": to avoid a fault in one dimension, hops in another
    // dimension must occur before and after it. yXY sandwiches X (avoids
    // X-link faults); xYX sandwiches Y. Dimension convention matches xyRoute:
    // X = column axis, Y = row axis.
    //
    // (Deadlock-freedom with 2 VCs requires the wild-hop order to be the
    // reverse of the DOR order, e.g. yXY; MeshSim is event-level so this is
    // informational only.)

    // Dimension-order route honoring faults. Returns the link path, or
    // nullopt if this DOR path crosses a failed/absent link. order: "XY"/"YX".
    std::optional<std::vector<ComponentId>>
    dorRoute(size_t src_idx, size_t dst_idx, const std::string& order) const {
        auto [sr, sc] = idxToCoord(src_idx);
        auto [dr, dc] = idxToCoord(dst_idx);
        long cr = static_cast<long>(sr), cc = static_cast<long>(sc);
        std::vector<ComponentId> path;
        for (char dim : order) {
            if (dim == 'X') {
                while (cc != static_cast<long>(dc)) {
                    long nc = cc + (static_cast<long>(dc) > cc ? 1 : -1);
                    auto link = tryGetLink_(cr, cc, cr, nc);
                    if (!link) return std::nullopt;
                    path.push_back(*link);
                    cc = nc;
                }
            } else {  // 'Y'
                while (cr != static_cast<long>(dr)) {
                    long nr = cr + (static_cast<long>(dr) > cr ? 1 : -1);
                    auto link = tryGetLink_(cr, cc, nr, cc);
                    if (!link) return std::nullopt;
                    path.push_back(*link);
                    cr = nr;
                }
            }
        }
        return path;
    }

    // Fault-tolerant one-shot route from src to dst as a link-id path. Tries
    // preferred DOR first. If its first failed edge is in X, yXY is preferred;
    // if it is in Y, xYX is preferred. BFS fallback is opt-in only because it
    // is not pure sandwich routing. Throws if no route exists.
    std::vector<ComponentId> wfrRoute(size_t src_idx, size_t dst_idx,
                                      const std::string& preferred_order = "XY",
                                      bool use_bfs_fallback = false) const {
        if (src_idx == dst_idx) return {};

        if (preferred_order != "XY" && preferred_order != "YX") {
            throw std::invalid_argument("wfrRoute: preferred_order must be XY or YX");
        }
        const std::string alternate_order = (preferred_order == "XY") ? "YX" : "XY";
        const char failed_dim = firstDorFailureDim_(src_idx, dst_idx, preferred_order);

        std::vector<std::string> algorithms;
        if (failed_dim == 'X') {
            algorithms = {preferred_order, "yXY", "xYX", alternate_order};
        } else if (failed_dim == 'Y') {
            algorithms = {preferred_order, "xYX", "yXY", alternate_order};
        } else {
            algorithms = {preferred_order};
        }

        for (const auto& alg : algorithms) {
            std::vector<std::vector<ComponentId>> candidates;
            wfrCandidates_(src_idx, dst_idx, alg, candidates);
            if (!candidates.empty()) {
                return *std::min_element(
                    candidates.begin(),
                    candidates.end(),
                    [](const auto& a, const auto& b) { return a.size() < b.size(); });
            }
        }

        if (use_bfs_fallback) {
            auto bfs = bfsRoute_(src_idx, dst_idx);
            if (!bfs.empty()) return bfs;
        }
        throw std::runtime_error("wfrRoute: no fault-tolerant route exists");
    }

    // Recursive segment-level sandwich route. This mirrors the Python
    // reference app/description/routing.py::wfr_nested_path. It repeatedly
    // tries a full DOR segment, then sandwiches the first failed dimension from
    // the current segment start. Same-dimension expansion is used only when
    // the normal opposite-dimension lane cannot produce a route.
    std::vector<ComponentId> wfrNestedRoute(size_t src_idx, size_t dst_idx,
                                            const std::string& preferred_order = "XY",
                                            size_t max_sandwiches = 3,
                                            bool avoid_used_nodes = true,
                                            bool use_bfs_fallback = false) const {
        if (src_idx == dst_idx) return {};
        if (preferred_order != "XY" && preferred_order != "YX") {
            throw std::invalid_argument("wfrNestedRoute: preferred_order must be XY or YX");
        }

        const std::array<std::string, 2> orders =
            (preferred_order == "XY")
                ? std::array<std::string, 2>{"XY", "YX"}
                : std::array<std::string, 2>{"YX", "XY"};

        for (const auto& order : orders) {
            std::set<size_t> used_nodes{src_idx};
            std::set<std::pair<size_t, size_t>> used_edges;
            auto path = nestedSandwichDfs_(
                src_idx,
                dst_idx,
                order,
                max_sandwiches,
                avoid_used_nodes,
                used_nodes,
                used_edges);
            if (path) return *path;
        }

        if (use_bfs_fallback) {
            auto bfs = bfsRoute_(src_idx, dst_idx);
            if (!bfs.empty()) return bfs;
        }
        throw std::runtime_error("wfrNestedRoute: no fault-tolerant route exists");
    }

    // Dispatch: fault-tolerant WFR when the mesh has faults, plain XY otherwise.
    std::vector<ComponentId> route(size_t src_idx, size_t dst_idx) const {
        if (hasFaults()) return wfrNestedRoute(src_idx, dst_idx);
        return xyRoute(src_idx, dst_idx);
    }

    // Get neighbor position in a direction (returns false if no neighbor)
    bool getNeighbor(size_t row, size_t col, Direction dir,
                     size_t& out_row, size_t& out_col) const {
        switch (dir) {
            case Direction::NORTH:
                if (row == 0) return false;
                out_row = row - 1;
                out_col = col;
                return true;
            case Direction::SOUTH:
                if (row + 1 >= rows_) return false;
                out_row = row + 1;
                out_col = col;
                return true;
            case Direction::WEST:
                if (col == 0) return false;
                out_row = row;
                out_col = col - 1;
                return true;
            case Direction::EAST:
                if (col + 1 >= cols_) return false;
                out_row = row;
                out_col = col + 1;
                return true;
        }
        return false;
    }

    // Print topology info with visual link representation
    void printInfo() const {
        std::cout << "Mesh2D Topology: " << rows_ << " x " << cols_ << "\n";
        std::cout << "  Cards: " << getNumCards() << "\n";
        std::cout << "  Links: " << getNumLinks() << "\n";
        std::cout << "\n  Topology Map (Card[id] with Link ids on edges):\n\n";

        // Use fixed-width format for perfect alignment
        // Card: "[XX]" = 4 chars
        // Horizontal link: "<-XX/XX->" = 9 chars
        // Cell width = 13 chars

        for (size_t r = 0; r < rows_; ++r) {
            // Row of cards with horizontal links
            std::cout << "    ";
            for (size_t c = 0; c < cols_; ++c) {
                // Print card [XX] - 4 chars
                char card_str[8];
                snprintf(card_str, sizeof(card_str), "[%2lu]",
                         static_cast<unsigned long>(cards_[r][c]));
                std::cout << card_str;

                // Print horizontal links <-XX/XX-> (9 chars)
                if (c + 1 < cols_) {
                    ComponentId east_link = getLink(r, c, Direction::EAST);
                    ComponentId west_link = getLink(r, c + 1, Direction::WEST);
                    char hlink[16];
                    snprintf(hlink, sizeof(hlink), "<-%2lu/%2lu->",
                             static_cast<unsigned long>(east_link),
                             static_cast<unsigned long>(west_link));
                    std::cout << hlink;
                }
            }
            std::cout << "\n";

            // Row of vertical links - aligned under cards
            // Card width = 4, horizontal link width = 9, cell width = 13
            if (r + 1 < rows_) {
                std::cout << "    ";
                for (size_t c = 0; c < cols_; ++c) {
                    ComponentId south_link = getLink(r, c, Direction::SOUTH);
                    ComponentId north_link = getLink(r + 1, c, Direction::NORTH);

                    // Print vertical link in exactly 4 chars to match card width
                    // Format: "S/N " where S=south, N=north
                    char vlink[8];
                    snprintf(vlink, sizeof(vlink), "%lu/%lu",
                             static_cast<unsigned long>(south_link),
                             static_cast<unsigned long>(north_link));

                    // Print 4 chars for the link (matching card width)
                    std::cout << std::setw(4) << std::left << vlink << std::right;

                    if (c + 1 < cols_) {
                        // Print 9 spaces to match horizontal link width
                        std::cout << "         ";
                    }
                }
                std::cout << "\n";
            }
        }
        std::cout << "\n  Format: [card] <-east/west-> | south/north (down/up)\n";
    }

    // Get link endpoints (source and destination card indices) from link ID
    // Returns {src_idx, dst_idx} or {SIZE_MAX, SIZE_MAX} if not found
    std::pair<size_t, size_t> getLinkEndpoints(ComponentId link_id) const {
        for (const auto& [key, id] : links_) {
            if (id == link_id) {
                const auto& [from_pos, to_pos] = key;
                size_t src_idx = coordToIdx(from_pos.first, from_pos.second);
                size_t dst_idx = coordToIdx(to_pos.first, to_pos.second);
                return {src_idx, dst_idx};
            }
        }
        return {SIZE_MAX, SIZE_MAX};
    }

private:
    // --- Fault-tolerant routing helpers ---

    // Directed link id if (fr,fc)->(tr,tc) is an in-bounds, existing,
    // non-failed link; nullopt otherwise. Signed coords for bounds checks.
    std::optional<ComponentId> tryGetLink_(long fr, long fc, long tr, long tc) const {
        if (fr < 0 || fr >= static_cast<long>(rows_) ||
            fc < 0 || fc >= static_cast<long>(cols_) ||
            tr < 0 || tr >= static_cast<long>(rows_) ||
            tc < 0 || tc >= static_cast<long>(cols_)) {
            return std::nullopt;
        }
        auto key = std::make_pair(
            std::make_pair(static_cast<size_t>(fr), static_cast<size_t>(fc)),
            std::make_pair(static_cast<size_t>(tr), static_cast<size_t>(tc)));
        auto it = links_.find(key);
        if (it == links_.end() || !isLinkAvailable(it->second)) {
            return std::nullopt;
        }
        return it->second;
    }

    std::optional<ComponentId> linkByIdx_(size_t src_idx, size_t dst_idx) const {
        auto [sr, sc] = idxToCoord(src_idx);
        auto [dr, dc] = idxToCoord(dst_idx);
        return tryGetLink_(
            static_cast<long>(sr),
            static_cast<long>(sc),
            static_cast<long>(dr),
            static_cast<long>(dc));
    }

    std::optional<size_t> stepToward_(size_t cur_idx, size_t dst_idx, char dim) const {
        auto [r, c] = idxToCoord(cur_idx);
        auto [dr, dc] = idxToCoord(dst_idx);
        if (dim == 'X') {
            if (c == dc) return std::nullopt;
            const long nc = static_cast<long>(c) + (dc > c ? 1 : -1);
            return coordToIdx(r, static_cast<size_t>(nc));
        }
        if (dim == 'Y') {
            if (r == dr) return std::nullopt;
            const long nr = static_cast<long>(r) + (dr > r ? 1 : -1);
            return coordToIdx(static_cast<size_t>(nr), c);
        }
        throw std::invalid_argument("stepToward_: dim must be X or Y");
    }

    std::optional<size_t> stepInDim_(size_t cur_idx, char dim, int sign) const {
        auto [r, c] = idxToCoord(cur_idx);
        if (dim == 'X') {
            const long nc = static_cast<long>(c) + sign;
            if (nc < 0 || nc >= static_cast<long>(cols_)) return std::nullopt;
            return coordToIdx(r, static_cast<size_t>(nc));
        }
        if (dim == 'Y') {
            const long nr = static_cast<long>(r) + sign;
            if (nr < 0 || nr >= static_cast<long>(rows_)) return std::nullopt;
            return coordToIdx(static_cast<size_t>(nr), c);
        }
        throw std::invalid_argument("stepInDim_: dim must be X or Y");
    }

    char oppositeDim_(char dim) const {
        if (dim == 'X') return 'Y';
        if (dim == 'Y') return 'X';
        throw std::invalid_argument("oppositeDim_: dim must be X or Y");
    }

    std::array<int, 2> towardSigns_(size_t cur_idx, size_t dst_idx, char dim) const {
        auto [r, c] = idxToCoord(cur_idx);
        auto [dr, dc] = idxToCoord(dst_idx);
        if (dim == 'X') {
            return (dc < c) ? std::array<int, 2>{-1, 1} : std::array<int, 2>{1, -1};
        }
        if (dim == 'Y') {
            return (dr < r) ? std::array<int, 2>{-1, 1} : std::array<int, 2>{1, -1};
        }
        throw std::invalid_argument("towardSigns_: dim must be X or Y");
    }

    char firstDorFailureDim_(size_t src_idx, size_t dst_idx, const std::string& order) const {
        size_t cur = src_idx;
        for (char dim : order) {
            while (true) {
                auto nxt = stepToward_(cur, dst_idx, dim);
                if (!nxt) break;
                if (!linkByIdx_(cur, *nxt)) return dim;
                cur = *nxt;
            }
        }
        return '\0';
    }

    std::optional<ComponentId> nestedEdgeLink_(
        size_t src_idx,
        size_t dst_idx,
        const std::set<size_t>& used_nodes,
        const std::set<std::pair<size_t, size_t>>& used_edges,
        bool avoid_used_nodes,
        size_t final_dst) const {
        const auto edge = std::make_pair(src_idx, dst_idx);
        if (used_edges.find(edge) != used_edges.end()) return std::nullopt;
        if (avoid_used_nodes && dst_idx != final_dst &&
            used_nodes.find(dst_idx) != used_nodes.end()) {
            return std::nullopt;
        }
        return linkByIdx_(src_idx, dst_idx);
    }

    struct NestedDorResult_ {
        std::optional<std::vector<ComponentId>> path;
        char failed_dim = '\0';
    };

    NestedDorResult_ nestedDorSegment_(
        size_t src_idx,
        size_t dst_idx,
        const std::string& order,
        bool avoid_used_nodes,
        std::set<size_t> used_nodes,
        std::set<std::pair<size_t, size_t>> used_edges) const {
        size_t cur = src_idx;
        std::vector<ComponentId> path;

        for (char dim : order) {
            while (true) {
                auto nxt = stepToward_(cur, dst_idx, dim);
                if (!nxt) break;
                auto link = nestedEdgeLink_(
                    cur,
                    *nxt,
                    used_nodes,
                    used_edges,
                    avoid_used_nodes,
                    dst_idx);
                if (!link) {
                    return {std::nullopt, dim};
                }
                path.push_back(*link);
                used_nodes.insert(*nxt);
                used_edges.insert({cur, *nxt});
                cur = *nxt;
            }
        }

        if (cur == dst_idx) {
            return {path, '\0'};
        }
        return {std::nullopt, '\0'};
    }

    std::optional<std::vector<ComponentId>> nestedSandwichDfs_(
        size_t cur_idx,
        size_t dst_idx,
        const std::string& order,
        size_t remaining,
        bool avoid_used_nodes,
        const std::set<size_t>& used_nodes,
        const std::set<std::pair<size_t, size_t>>& used_edges) const {
        if (cur_idx == dst_idx) return std::vector<ComponentId>{};

        auto dor = nestedDorSegment_(
            cur_idx,
            dst_idx,
            order,
            avoid_used_nodes,
            used_nodes,
            used_edges);
        if (dor.path) return dor.path;
        if (dor.failed_dim == '\0' || remaining == 0) return std::nullopt;

        const char other = oppositeDim_(dor.failed_dim);
        const std::string next_order{dor.failed_dim, other};
        auto signs = towardSigns_(cur_idx, dst_idx, other);
        for (int sign : signs) {
            auto path = tryNestedPrefixes_(
                cur_idx,
                dst_idx,
                other,
                sign,
                next_order,
                remaining - 1,
                avoid_used_nodes,
                used_nodes,
                used_edges);
            if (path) return path;
        }

        auto same_signs = towardSigns_(cur_idx, dst_idx, dor.failed_dim);
        for (int sign : std::array<int, 2>{same_signs[1], same_signs[0]}) {
            auto path = tryNestedPrefixes_(
                cur_idx,
                dst_idx,
                dor.failed_dim,
                sign,
                order,
                remaining - 1,
                avoid_used_nodes,
                used_nodes,
                used_edges);
            if (path) return path;
        }

        return std::nullopt;
    }

    std::optional<std::vector<ComponentId>> tryNestedPrefixes_(
        size_t start_idx,
        size_t dst_idx,
        char dim,
        int sign,
        const std::string& next_order,
        size_t remaining,
        bool avoid_used_nodes,
        const std::set<size_t>& used_nodes,
        const std::set<std::pair<size_t, size_t>>& used_edges) const {
        size_t cur = start_idx;
        std::vector<ComponentId> prefix;
        std::set<size_t> local_nodes = used_nodes;
        std::set<std::pair<size_t, size_t>> local_edges = used_edges;

        while (true) {
            auto nxt = stepInDim_(cur, dim, sign);
            if (!nxt) break;
            auto link = nestedEdgeLink_(
                cur,
                *nxt,
                local_nodes,
                local_edges,
                avoid_used_nodes,
                dst_idx);
            if (!link) break;

            prefix.push_back(*link);
            local_nodes.insert(*nxt);
            local_edges.insert({cur, *nxt});

            auto rest = nestedSandwichDfs_(
                *nxt,
                dst_idx,
                next_order,
                remaining,
                avoid_used_nodes,
                local_nodes,
                local_edges);
            if (rest) {
                std::vector<ComponentId> full = prefix;
                full.insert(full.end(), rest->begin(), rest->end());
                return full;
            }
            if (*nxt == dst_idx) break;
            cur = *nxt;
        }
        return std::nullopt;
    }

    // Generate all valid paths for one WFR algorithm (e.g. "yXY"): lowercase
    // prefix = wild-hop dimensions (each tried + and -), uppercase suffix =
    // DOR order.
    void wfrCandidates_(size_t src_idx, size_t dst_idx, const std::string& algorithm,
                        std::vector<std::vector<ComponentId>>& out) const {
        std::vector<char> wild;
        size_t i = 0;
        while (i < algorithm.size() && std::islower(static_cast<unsigned char>(algorithm[i]))) {
            wild.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(algorithm[i]))));
            ++i;
        }
        std::string order = algorithm.substr(i);

        auto [sr, sc] = idxToCoord(src_idx);
        size_t combos = static_cast<size_t>(1) << wild.size();
        for (size_t mask = 0; mask < combos; ++mask) {
            long cr = static_cast<long>(sr), cc = static_cast<long>(sc);
            std::vector<ComponentId> prefix;
            bool ok = true;
            for (size_t w = 0; w < wild.size(); ++w) {
                int sign = ((mask >> w) & 1) ? -1 : 1;
                long nr = cr, nc = cc;
                if (wild[w] == 'X') nc = cc + sign; else nr = cr + sign;
                auto link = tryGetLink_(cr, cc, nr, nc);
                if (!link) { ok = false; break; }
                prefix.push_back(*link);
                cr = nr; cc = nc;
            }
            if (!ok) continue;
            auto rest = dorRoute(coordToIdx(static_cast<size_t>(cr), static_cast<size_t>(cc)),
                                 dst_idx, order);
            if (!rest) continue;
            std::vector<ComponentId> full = prefix;
            full.insert(full.end(), rest->begin(), rest->end());
            out.push_back(std::move(full));
        }
    }

    // Shortest path over alive links (BFS); link-id path or {} if unreachable.
    std::vector<ComponentId> bfsRoute_(size_t src_idx, size_t dst_idx) const {
        std::map<size_t, long> parent;
        std::queue<size_t> q;
        q.push(src_idx);
        parent[src_idx] = -1;
        const std::array<std::pair<int, int>, 4> dirs = {{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}};
        while (!q.empty()) {
            size_t u = q.front();
            q.pop();
            if (u == dst_idx) break;
            auto [r, c] = idxToCoord(u);
            for (const auto& d : dirs) {
                long nr = static_cast<long>(r) + d.first;
                long nc = static_cast<long>(c) + d.second;
                auto link = tryGetLink_(static_cast<long>(r), static_cast<long>(c), nr, nc);
                if (!link) continue;
                size_t v = coordToIdx(static_cast<size_t>(nr), static_cast<size_t>(nc));
                if (parent.count(v)) continue;
                parent[v] = static_cast<long>(u);
                q.push(v);
            }
        }
        if (!parent.count(dst_idx)) return {};
        std::vector<size_t> nodes;
        long cur = static_cast<long>(dst_idx);
        while (cur != -1) {
            nodes.push_back(static_cast<size_t>(cur));
            cur = parent[static_cast<size_t>(cur)];
        }
        std::reverse(nodes.begin(), nodes.end());
        std::vector<ComponentId> links;
        for (size_t n = 0; n + 1 < nodes.size(); ++n) {
            auto [r1, c1] = idxToCoord(nodes[n]);
            auto [r2, c2] = idxToCoord(nodes[n + 1]);
            links.push_back(*tryGetLink_(static_cast<long>(r1), static_cast<long>(c1),
                                         static_cast<long>(r2), static_cast<long>(c2)));
        }
        return links;
    }

    size_t rows_;
    size_t cols_;

    // cards_[row][col] = ComponentId
    std::vector<std::vector<ComponentId>> cards_;

    // links_[{from_pos, to_pos}] = ComponentId
    using Position = std::pair<size_t, size_t>;
    std::map<std::pair<Position, Position>, ComponentId> links_;

    // link_directions_[{row, col}][direction] = ComponentId
    std::map<Position, std::map<Direction, ComponentId>> link_directions_;

    std::vector<ComponentId> compute_resources_;
    std::vector<ComponentId> memory_nodes_;

    // Directed links marked unavailable for routing (fault model).
    std::set<ComponentId> failed_links_;
};

// Helper function to convert direction to string
inline std::string directionToString(Direction dir) {
    switch (dir) {
        case Direction::NORTH: return "NORTH";
        case Direction::SOUTH: return "SOUTH";
        case Direction::WEST: return "WEST";
        case Direction::EAST: return "EAST";
    }
    return "UNKNOWN";
}

// Helper function to get opposite direction
inline Direction oppositeDirection(Direction dir) {
    switch (dir) {
        case Direction::NORTH: return Direction::SOUTH;
        case Direction::SOUTH: return Direction::NORTH;
        case Direction::WEST: return Direction::EAST;
        case Direction::EAST: return Direction::WEST;
    }
    return dir;
}

} // namespace meshsim
