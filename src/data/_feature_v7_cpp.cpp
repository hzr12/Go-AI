// V7 spatial features — complete C++ implementation.
// Port of feature_v7.py + feature_v7_ladders.py + area_ownership_map.
// ch0/1/2/3/4/5/6/9-13: pure C++
// ch14/15/16/17: complete ladder search
// ch18/19: Benson area with TAX_NONE

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <cstring>
#include <algorithm>
#include <set>
#include <functional>

namespace py = pybind11;

static constexpr int N = 19 * 19;
static constexpr int SPATIAL = 22;
static constexpr int MAX_BUDGET = 25000;

enum Color : int8_t { EMPTY = 0, BLACK = 1, WHITE = 2, WALL = 3 };

// Official 4-neighborhood order: up, left, right, down.  The flat offsets
// (±1) must never be applied without the row check, or column 0/18 wraps to
// the other side of the board (the Python reference uses a walled board).
static inline int neighbors4(int p, int* out) {
    const int r = p / 19, c = p - r * 19;
    int k = 0;
    if (r > 0) out[k++] = p - 19;
    if (c > 0) out[k++] = p - 1;
    if (c < 18) out[k++] = p + 1;
    if (r < 18) out[k++] = p + 19;
    return k;
}

// ===========================================================================
// Label chains (4-connected components)
// ===========================================================================
static void label_chains(const int8_t* colors, int color,
                          std::vector<int>& chain_of,
                          std::vector<std::vector<int>>& stones,
                          std::vector<std::vector<int>>& libs) {
    chain_of.assign(N, -1);
    stones.clear();
    libs.clear();
    
    std::vector<int> q;
    int cid = 0;
    for (int ii = 0; ii < N; ++ii) {
        if (colors[ii] != color || chain_of[ii] != -1) continue;
        q.clear();
        q.push_back(ii);
        chain_of[ii] = cid;
        int h = 0;
        while (h < (int)q.size()) {
            int cur = q[h++];
            int nb[4];
            int nn = neighbors4(cur, nb);
            for (int t = 0; t < nn; ++t) {
                int adj = nb[t];
                if (colors[adj] != color || chain_of[adj] != -1) continue;
                chain_of[adj] = cid;
                q.push_back(adj);
            }
        }
        stones.push_back(q);
        q.clear();
        cid++;
    }
    
    for (int ci = 0; ci < cid; ++ci) {
        std::vector<int> li;
        std::vector<bool> counted(N, false);
        for (int stone : stones[ci]) {
            int nb[4];
            int nn = neighbors4(stone, nb);
            for (int t = 0; t < nn; ++t) {
                int adj = nb[t];
                if (colors[adj] != EMPTY || counted[adj]) continue;
                counted[adj] = true;
                li.push_back(adj);
            }
        }
        libs.push_back(li);
    }
}

// ===========================================================================
// Ladder search board
// ===========================================================================
struct LBoard {
    int8_t colors[N];
    std::vector<std::vector<int>> chains;
    std::vector<std::vector<int>> libs;
    std::vector<int> chain_of;
    int n_chains, ko_loc, n;
    
    void init(const int8_t* src, int n) {
        this->n = n;
        std::memcpy(colors, src, N);
        ko_loc = -1;
        chain_of.assign(N, -1);
        chains.clear();
        libs.clear();
        for (int c : {BLACK, WHITE}) {
            std::vector<int> cof;
            std::vector<std::vector<int>> ch, li;
            label_chains(colors, c, cof, ch, li);
            for (int i = 0; i < N; ++i)
                if (cof[i] >= 0) chain_of[i] = cof[i] + (int)chains.size();
            chains.insert(chains.end(), ch.begin(), ch.end());
            libs.insert(libs.end(), li.begin(), li.end());
        }
        n_chains = (int)chains.size();
    }
    
    int num_liberties(int loc) const {
        if (loc < 0 || loc >= N || chain_of[loc] < 0) return 0;
        return (int)libs[chain_of[loc]].size();
    }
    
    int8_t stone(int loc) const { return colors[loc]; }
    
    bool is_legal(int loc, int pla) const {
        if (colors[loc] != EMPTY || loc == ko_loc) return false;
        int8_t opp = (pla == BLACK) ? WHITE : BLACK;
        int nb[4];
        int nn = neighbors4(loc, nb);
        for (int t = 0; t < nn; ++t) {
            int adj = nb[t];
            int8_t c = colors[adj];
            if (c == EMPTY) return true;
            if (c == pla) {
                if (num_liberties(adj) > 1) return true;
            } else if (c == opp) {
                if (num_liberties(adj) == 1) return true;
            }
        }
        return false;
    }
};

// ===========================================================================
// Ladder search helpers
// ===========================================================================
static int find_liberties(const LBoard& bd, int loc, std::vector<int>& buf, int buf_start, int buf_idx) {
    std::set<int> seen(buf.begin() + buf_start, buf.begin() + buf_idx);
    int added = 0;
    for (int stone : bd.chains[bd.chain_of[loc]]) {
        int nb[4];
        int nn = neighbors4(stone, nb);
        for (int t = 0; t < nn; ++t) {
            int adj = nb[t];
            if (bd.colors[adj] != EMPTY) continue;
            if (seen.count(adj)) continue;
            seen.insert(adj);
            while ((int)buf.size() <= buf_idx + added) buf.push_back(0);
            buf[buf_idx + added++] = adj;
        }
    }
    return added;
}

static int find_liberty_gaining_captures(const LBoard& bd, int loc, std::vector<int>& buf, int buf_start, int buf_idx) {
    int8_t color = bd.stone(loc);
    int8_t opp = (color == BLACK) ? WHITE : BLACK;
    std::set<int> seen_cap, seen_pt(buf.begin() + buf_start, buf.begin() + buf_idx);
    int added = 0;
    for (int stone : bd.chains[bd.chain_of[loc]]) {
        int nb[4];
        int nn = neighbors4(stone, nb);
        for (int t = 0; t < nn; ++t) {
            int adj = nb[t];
            if (bd.colors[adj] != opp) continue;
            int cid = bd.chain_of[adj];
            if (cid < 0 || (int)bd.libs[cid].size() != 1) continue;
            if (seen_cap.count(cid)) continue;
            seen_cap.insert(cid);
            for (int q : bd.libs[cid]) {
                if (seen_pt.count(q)) continue;
                seen_pt.insert(q);
                while ((int)buf.size() <= buf_idx + added) buf.push_back(0);
                buf[buf_idx + added++] = q;
            }
        }
    }
    return added;
}

// Helper: num immediate liberties of a location (adjacent EMPTY cells)
static int num_immediate_liberties(const LBoard& bd, int loc) {
    int k = 0;
    int nb[4];
    int nn = neighbors4(loc, nb);
    for (int t = 0; t < nn; ++t) {
        if (bd.colors[nb[t]] == EMPTY) k++;
    }
    return k;
}

// Helper: would placing at loc be a ko capture? (all 4 neighbors are opp, exactly one capturable)
static bool would_be_ko_capture(const LBoard& bd, int loc, int8_t pla) {
    if (bd.colors[loc] != EMPTY) return false;
    int8_t opp = (pla == BLACK) ? WHITE : BLACK;
    int nb[4];
    int nn = neighbors4(loc, nb);
    int opp_capturable_loc = -1;
    for (int t = 0; t < nn; ++t) {
        int adj = nb[t];
        int8_t c = bd.colors[adj];
        if (c == EMPTY || c == WALL) return false;
        if (c != opp) return false;
        if (c == opp && bd.num_liberties(adj) == 1) {
            if (opp_capturable_loc != -1) return false;
            opp_capturable_loc = adj;
        }
    }
    if (opp_capturable_loc == -1) return false;
    // Check capturable stone is single
    int cid = bd.chain_of[opp_capturable_loc];
    return (int)bd.chains[cid].size() == 1;
}

// Helper: does the chain at loc have any liberty-gaining captures?
static bool has_liberty_gaining_captures(const LBoard& bd, int loc) {
    int8_t color = bd.stone(loc);
    int8_t opp = (color == BLACK) ? WHITE : BLACK;
    for (int stone : bd.chains[bd.chain_of[loc]]) {
        int nb[4];
        int nn = neighbors4(stone, nb);
        for (int t = 0; t < nn; ++t) {
            int adj = nb[t];
            if (bd.colors[adj] == opp && bd.num_liberties(adj) == 1) return true;
        }
    }
    return false;
}

// Helper: num liberties after playing at loc (capped at max)
static int num_liberties_after_play(LBoard& bd, int loc, int8_t pla, int max_libs) {
    int8_t opp = (pla == BLACK) ? WHITE : BLACK;
    std::vector<int> libs;
    int num_captured_groups = 0;
    int captured_group_heads[4];
    
    int nb0[4];
    int nn0 = neighbors4(loc, nb0);
    for (int t = 0; t < nn0; ++t) {
        int adj = nb0[t];
        if (bd.colors[adj] == EMPTY) {
            libs.push_back(adj);
            if ((int)libs.size() >= max_libs) return max_libs;
        } else if (bd.colors[adj] == opp && bd.num_liberties(adj) == 1) {
            libs.push_back(adj);
            if ((int)libs.size() >= max_libs) return max_libs;
            int cid = bd.chain_of[adj];
            bool already_found = false;
            for (int j = 0; j < num_captured_groups; j++) {
                if (captured_group_heads[j] == cid) { already_found = true; break; }
            }
            if (!already_found) captured_group_heads[num_captured_groups++] = cid;
        }
    }
    
    auto would_be_empty = [&](int lc) -> bool {
        if (bd.colors[lc] == EMPTY) return true;
        if (bd.colors[lc] == opp) {
            for (int i = 0; i < num_captured_groups; i++)
                if (captured_group_heads[i] == bd.chain_of[lc]) return true;
        }
        return false;
    };
    
    int num_connecting_groups = 0;
    int connecting_group_heads[4];
    for (int t = 0; t < nn0; ++t) {
        int adj = nb0[t];
        if (bd.colors[adj] == pla) {
            int cid = bd.chain_of[adj];
            bool already_found = false;
            for (int j = 0; j < num_connecting_groups; j++) {
                if (connecting_group_heads[j] == cid) { already_found = true; break; }
            }
            if (!already_found) {
                connecting_group_heads[num_connecting_groups++] = cid;
                // Walk the chain
                int cur = adj;
                do {
                    int cnb[4];
                    int cnn = neighbors4(cur, cnb);
                    for (int k = 0; k < cnn; k++) {
                        int possible_lib = cnb[k];
                        if (possible_lib != loc && would_be_empty(possible_lib)) {
                            bool already_counted = false;
                            for (int l = 0; l < (int)libs.size(); l++) {
                                if (libs[l] == possible_lib) { already_counted = true; break; }
                            }
                            if (!already_counted) {
                                libs.push_back(possible_lib);
                                if ((int)libs.size() >= max_libs) return max_libs;
                            }
                        }
                    }
                    // Find next in chain
                    int next = -1;
                    for (int s : bd.chains[cid]) {
                        if (s == cur) {
                            // Find next stone in chain
                            int idx = -1;
                            for (int ii = 0; ii < (int)bd.chains[cid].size(); ii++) {
                                if (bd.chains[cid][ii] == cur) { idx = ii; break; }
                            }
                            if (idx >= 0 && idx + 1 < (int)bd.chains[cid].size())
                                next = bd.chains[cid][idx + 1];
                            else if (idx >= 0)
                                next = bd.chains[cid][0];
                            break;
                        }
                    }
                    if (next == -1) break;
                    cur = next;
                } while (cur != adj);
            }
        }
    }
    return (int)libs.size();
}

// Helper: count heuristic connection liberties x2 (not deduped, per C++ original)
static int count_heuristic_connection_liberties_x2(const LBoard& bd, int loc, int8_t pla) {
    int total = 0;
    int nb[4];
    int nn = neighbors4(loc, nb);
    for (int t = 0; t < nn; ++t) {
        int adj = nb[t];
        if (bd.colors[adj] == pla) {
            int nl = bd.num_liberties(adj);
            if (nl > 1) total += nl * 2 - 3;
        }
    }
    return total;
}

// Helper: check if two locations are adjacent (row/column aware)
static bool is_adjacent(int loc0, int loc1, int w) {
    (void)w;
    int nb[4];
    int nn = neighbors4(loc0, nb);
    for (int t = 0; t < nn; ++t)
        if (nb[t] == loc1) return true;
    return false;
}

static void play_move(LBoard& bd, int loc, int8_t pla) {
    int8_t opp = (pla == BLACK) ? WHITE : BLACK;
    bd.colors[loc] = pla;

    // Collect friendly chains to merge and enemy chains to update, exactly
    // like the Python reference `_Board._play`.
    std::vector<int> merged = {loc};
    std::set<int> merged_cids, opp_seen;
    std::vector<int> opp_cids;
    int nb[4];
    int nn = neighbors4(loc, nb);
    for (int t = 0; t < nn; ++t) {
        int adj = nb[t];
        int8_t c = bd.colors[adj];
        if (c == pla) {
            int cid = bd.chain_of[adj];
            if (cid >= 0 && merged_cids.insert(cid).second)
                merged.insert(merged.end(), bd.chains[cid].begin(), bd.chains[cid].end());
        } else if (c == opp) {
            int cid = bd.chain_of[adj];
            if (cid >= 0 && opp_seen.insert(cid).second) opp_cids.push_back(cid);
        }
    }

    int nid = bd.n_chains;
    bd.n_chains = nid + 1;
    for (int q : merged) bd.chain_of[q] = nid;
    if ((int)bd.chains.size() <= nid) {
        bd.chains.resize(nid + 1);
        bd.libs.resize(nid + 1);
    }
    bd.chains[nid] = merged;

    // Each adjacent enemy chain loses the liberty at `loc`; zero => captured.
    std::vector<int> captured;
    for (int cid : opp_cids) {
        auto& L = bd.libs[cid];
        for (size_t i = 0; i < L.size();) {
            if (L[i] == loc) L.erase(L.begin() + i);
            else ++i;
        }
        if (L.empty()) captured.push_back(cid);
    }

    int num_captured = 0;
    for (int cid : captured) {
        for (int q : bd.chains[cid]) {
            bd.colors[q] = EMPTY;
            bd.chain_of[q] = -1;
            num_captured++;
        }
    }

    // New chain's liberties are recomputed after captures.
    std::set<int> libset;
    for (int q : merged) {
        int qnb[4];
        int qnn = neighbors4(q, qnb);
        for (int t = 0; t < qnn; ++t)
            if (bd.colors[qnb[t]] == EMPTY) libset.insert(qnb[t]);
    }
    bd.libs[nid].assign(libset.begin(), libset.end());

    // Captured points become liberties of adjacent surviving chains.
    for (int cid : captured) {
        for (int q : bd.chains[cid]) {
            int qnb[4];
            int qnn = neighbors4(q, qnb);
            for (int t = 0; t < qnn; ++t) {
                int other = bd.chain_of[qnb[t]];
                if (other >= 0 && other < nid) {
                    auto& L = bd.libs[other];
                    if (std::find(L.begin(), L.end(), q) == L.end()) L.push_back(q);
                }
            }
        }
    }

    // Ko: capture exactly one stone, new chain is a single stone with one liberty.
    bd.ko_loc = -1;
    if (num_captured == 1 && merged.size() == 1 && bd.libs[nid].size() == 1) {
        for (int cid : captured) {
            for (int q : bd.chains[cid]) {
                if (is_adjacent(q, loc, 19)) { bd.ko_loc = q; break; }
            }
        }
    }
}

static void undo_move(LBoard& bd, const std::vector<int8_t>& saved_colors, int saved_ko,
                      const std::vector<std::vector<int>>& saved_chains,
                      const std::vector<std::vector<int>>& saved_libs,
                      int saved_n_chains) {
    std::memcpy(bd.colors, saved_colors.data(), N);
    bd.ko_loc = saved_ko;
    bd.chains = saved_chains;
    bd.libs = saved_libs;
    bd.n_chains = saved_n_chains;
    for (int i = 0; i < N; ++i) bd.chain_of[i] = -1;
    for (int cid = 0; cid < bd.n_chains; ++cid) {
        for (int s : bd.chains[cid]) bd.chain_of[s] = cid;
    }
}

// ===========================================================================
// Main ladder search
// ===========================================================================
static bool search_ladder(LBoard& bd, int loc, bool defender_first,
                          std::vector<int>& buf, int& node_count) {
    if (loc < 0 || loc >= N) return false;
    if (bd.stone(loc) != BLACK && bd.stone(loc) != WHITE) return false;
    
    int libs = bd.num_liberties(loc);
    if (libs <= 0) return false;
    if (libs > 2 || (defender_first && libs > 1)) return false;
    
    int8_t pla = bd.stone(loc);
    int8_t opp = (pla == BLACK) ? WHITE : BLACK;
    int ko_saved = bd.ko_loc;
    if (defender_first) bd.ko_loc = -1;
    
    int stack_size = bd.n * bd.n * 3 / 2 + 1;
    std::vector<std::vector<int>> move_list(stack_size);
    std::vector<int> move_start(stack_size, 0), move_len(stack_size, 0), move_cur(stack_size, -1);
    std::vector<std::vector<int8_t>> saved_colors;
    std::vector<int> saved_ko;
    std::vector<std::vector<std::vector<int>>> saved_chains;
    std::vector<std::vector<std::vector<int>>> saved_libs;
    std::vector<int> saved_n_chains;
    
    int stack_idx = 0;
    bool return_value = false, from_deeper = false;
    move_cur[0] = -1;
    
    while (true) {
        if (stack_idx < 0) {
            bd.ko_loc = ko_saved;
            return return_value;
        }
        if (stack_idx >= stack_size - 1) {
            return_value = true; from_deeper = true; stack_idx--; continue;
        }
        if (node_count >= MAX_BUDGET) {
            stack_idx--;
            while (stack_idx >= 0) {
                undo_move(bd, saved_colors.back(), saved_ko.back(),
                         saved_chains.back(), saved_libs.back(), saved_n_chains.back());
                saved_colors.pop_back(); saved_ko.pop_back();
                saved_chains.pop_back(); saved_libs.pop_back(); saved_n_chains.pop_back();
                stack_idx--;
            }
            return false;
        }
        
        bool is_defender = defender_first ? (stack_idx % 2 == 0) : (stack_idx % 2 == 1);

        if (move_cur[stack_idx] == -1) {
            libs = bd.num_liberties(loc);
            if (!is_defender && libs <= 1) { return_value = true; from_deeper = true; stack_idx--; continue; }
            if (!is_defender && libs >= 3) { return_value = false; from_deeper = true; stack_idx--; continue; }
            if (is_defender && libs >= 2) { return_value = false; from_deeper = true; stack_idx--; continue; }
            if (is_defender && bd.ko_loc != -1) { return_value = false; from_deeper = true; stack_idx--; continue; }

            int start = move_start[stack_idx];
            if (is_defender) {
                move_len[stack_idx] = find_liberty_gaining_captures(bd, loc, buf, start, start);
                move_len[stack_idx] += find_liberties(bd, loc, buf, start, start + move_len[stack_idx]);
                // Full bound check matching Python's bound_num_liberties_after_play
                if (move_len[stack_idx] >= 1) {
                    int last_move = buf[start + move_len[stack_idx] - 1];
                    // Compute lower and upper bound of libs after playing at last_move
                    int8_t color = bd.stone(loc);
                    int8_t pla = color;
                    int8_t opp = (pla == BLACK) ? WHITE : BLACK;
                    int num_immediate = 0, num_caps = 0, pot_from_caps = 0;
                    int num_conn = 0, max_conn = 0;
                    int bn[4];
                    int bnn = neighbors4(last_move, bn);
                    for (int t = 0; t < bnn; ++t) {
                        int adj = bn[t];
                        int8_t c = bd.colors[adj];
                        if (c == EMPTY) {
                            num_immediate++;
                        } else if (c == opp) {
                            int cid = bd.chain_of[adj];
                            if (cid >= 0 && (int)bd.libs[cid].size() == 1) {
                                num_caps++;
                                pot_from_caps += (int)bd.chains[cid].size();
                            }
                        } else if (c == pla) {
                            int cid = bd.chain_of[adj];
                            if (cid >= 0) {
                                int conn = (int)bd.libs[cid].size() - 1;
                                num_conn += conn;
                                if (conn > max_conn) max_conn = conn;
                            }
                        }
                    }
                    int lb = num_caps + ((max_conn > num_immediate) ? max_conn : num_immediate);
                    int ub = num_immediate + pot_from_caps + num_conn;
                    if (lb >= 3) {
                        return_value = false; from_deeper = true; stack_idx--; continue;
                    }
                    if (move_len[stack_idx] == 1 && ub <= 1) {
                        return_value = true; from_deeper = true; stack_idx--; continue;
                    }
                }
            } else {
                move_len[stack_idx] = find_liberties(bd, loc, buf, start, start);
                if ((int)buf.size() >= 2 && move_len[stack_idx] >= 2) {
                    int libs0 = num_immediate_liberties(bd, buf[start]);
                    int libs1 = num_immediate_liberties(bd, buf[start + 1]);

                    // Double-ko death special case (matching KataGo board.cpp:1750-1754)
                    if (libs0 == 0 && libs1 == 0
                        && would_be_ko_capture(bd, buf[start], opp)
                        && would_be_ko_capture(bd, buf[start + 1], opp)) {
                        if (num_liberties_after_play(bd, buf[start], pla, 3) <= 2
                            && num_liberties_after_play(bd, buf[start + 1], pla, 3) <= 2) {
                            if (!has_liberty_gaining_captures(bd, loc)) {
                                return_value = true; from_deeper = true; stack_idx--; continue;
                            }
                        }
                    }

                    int delta = buf[start + 1] - buf[start];
                    bool adjacent = is_adjacent(buf[start], buf[start + 1], bd.n);
                    if (!adjacent) {
                        if (libs0 >= 3 && libs1 >= 3) {
                            return_value = false; from_deeper = true; stack_idx--; continue;
                        } else if (libs0 >= 3) {
                            move_len[stack_idx] = 1;
                        } else if (libs1 >= 3) {
                            buf[start] = buf[start + 1];
                            move_len[stack_idx] = 1;
                        }
                    }
                    // Heuristic sort: try the move that gives fewer libs first
                    if (move_len[stack_idx] > 1) {
                        int h0 = libs0 * 2 + count_heuristic_connection_liberties_x2(bd, buf[start], pla);
                        int h1 = libs1 * 2 + count_heuristic_connection_liberties_x2(bd, buf[start + 1], pla);
                        if (h1 > h0) {
                            int tmp = buf[start];
                            buf[start] = buf[start + 1];
                            buf[start + 1] = tmp;
                        }
                    }
                }
            }
            move_cur[stack_idx] = 0;
        } else {
            // Returning from a deeper search (Python's `else` branch).
            // Undo this level's move before trying the next one.
            if (from_deeper) {
                undo_move(bd, saved_colors.back(), saved_ko.back(),
                          saved_chains.back(), saved_libs.back(), saved_n_chains.back());
                saved_colors.pop_back(); saved_ko.pop_back();
                saved_chains.pop_back(); saved_libs.pop_back(); saved_n_chains.pop_back();
            }
            if (is_defender && !return_value) {
                from_deeper = true;
                stack_idx--;
                continue;
            }
            if (!is_defender && return_value) {
                from_deeper = true;
                stack_idx--;
                continue;
            }
            move_cur[stack_idx]++;
        }
        
        if (move_cur[stack_idx] >= move_len[stack_idx]) {
            return_value = is_defender;
            from_deeper = true;
            stack_idx--;
            continue;
        }

        int move = buf[move_start[stack_idx] + move_cur[stack_idx]];
        int8_t p = is_defender ? pla : opp;

        if (!bd.is_legal(move, p)) {
            // Illegal move treated as "failure" for current side (matching Python)
            return_value = is_defender;
            from_deeper = false;
            continue;
        }

        saved_colors.push_back(std::vector<int8_t>(bd.colors, bd.colors + N));
        saved_ko.push_back(bd.ko_loc);
        saved_chains.push_back(bd.chains);
        saved_libs.push_back(bd.libs);
        saved_n_chains.push_back(bd.n_chains);
        play_move(bd, move, p);
        node_count++;
        stack_idx++;
        move_cur[stack_idx] = -1;
        from_deeper = false;
        move_start[stack_idx] = move_start[stack_idx - 1] + move_len[stack_idx - 1];
        move_len[stack_idx] = 0;
    }
}

// ===========================================================================
// attacker_first_2_libs variant
// ===========================================================================
static bool search_attacker_first_2_libs(LBoard& bd, int loc, 
                                            std::vector<int>& buf, 
                                            std::vector<int>& working_moves) {
    if (loc < 0 || loc >= N) return false;
    if (bd.stone(loc) != BLACK && bd.stone(loc) != WHITE) return false;
    if (bd.num_liberties(loc) != 2) return false;
    
    int8_t pla = bd.stone(loc);
    int8_t opp = (pla == BLACK) ? WHITE : BLACK;
    
    int mlen = find_liberties(bd, loc, buf, 0, 0);
    if (mlen < 2) return false;
    
    int move0 = buf[0], move1 = buf[1];
    
    auto attempt = [&](int m) -> bool {
        if (!bd.is_legal(m, opp)) return false;
        std::vector<int8_t> saved_colors(bd.colors, bd.colors + N);
        int saved_ko = bd.ko_loc;
        auto saved_chains = bd.chains;
        auto saved_libs = bd.libs;
        int saved_n_chains = bd.n_chains;
        
        play_move(bd, m, opp);
        int nc = 0;
        bool result = search_ladder(bd, loc, true, buf, nc);
        
        std::memcpy(bd.colors, saved_colors.data(), N);
        bd.ko_loc = saved_ko;
        bd.chains = saved_chains;
        bd.libs = saved_libs;
        bd.n_chains = saved_n_chains;
        for (int i = 0; i < N; ++i) bd.chain_of[i] = -1;
        for (int cid = 0; cid < bd.n_chains; ++cid) {
            for (int s : bd.chains[cid]) bd.chain_of[s] = cid;
        }
        
        return result;
    };
    
    bool move0_works = attempt(move0);
    bool move1_works = attempt(move1);
    
    if (move0_works || move1_works) {
        working_moves.clear();
        if (move0_works) working_moves.push_back(move0);
        if (move1_works) working_moves.push_back(move1);
        return true;
    }
    return false;
}

// ===========================================================================
// iterLadders
// ===========================================================================
static void iter_ladders(LBoard& bd, int8_t opp,
                          std::function<void(int, const std::vector<int>&)> f) {
    std::vector<int> buf;
    std::vector<int> working_moves;
    std::vector<int> solved_heads;
    std::vector<bool> solved_values;
    
    for (int i = 0; i < N; ++i) {
        if (bd.colors[i] != BLACK && bd.colors[i] != WHITE) continue;
        int libs = bd.num_liberties(i);
        if (libs != 1 && libs != 2) continue;
        
        int head = bd.chain_of[i];
        bool already_solved = false;
        for (size_t k = 0; k < solved_heads.size(); ++k) {
            if (solved_heads[k] == head) {
                already_solved = true;
                if (solved_values[k]) {
                    working_moves.clear();
                    f(i, working_moves);
                }
                break;
            }
        }
        if (already_solved) continue;
        
        bool laddered = false;
        if (libs == 1) {
            int nc = 0;
            laddered = search_ladder(bd, i, true, buf, nc);
        } else if (libs == 2) {
            working_moves.clear();
            laddered = search_attacker_first_2_libs(bd, i, buf, working_moves);
        }
        
        solved_heads.push_back(head);
        solved_values.push_back(laddered);
        if (laddered) f(i, working_moves);
    }
}

// ===========================================================================
// Benson area (TAX_NONE) — port of feature_v7.area_ownership_map
// ===========================================================================
static int label_regions(const int8_t* b, int8_t opp, std::vector<int>& rid) {
    rid.assign(N, 0);
    std::vector<int> stack;
    stack.reserve(N);
    int nreg = 0;
    for (int i = 0; i < N; ++i) {
        if (rid[i] != 0 || (b[i] != EMPTY && b[i] != opp)) continue;
        ++nreg;
        rid[i] = nreg;
        stack.clear();
        stack.push_back(i);
        while (!stack.empty()) {
            int cur = stack.back();
            stack.pop_back();
            int nb[4];
            int nn = neighbors4(cur, nb);
            for (int t = 0; t < nn; ++t) {
                int q = nb[t];
                if (rid[q] != 0 || (b[q] != EMPTY && b[q] != opp)) continue;
                rid[q] = nreg;
                stack.push_back(q);
            }
        }
    }
    // Official buildRegion only starts regions from empty points: drop a
    // component made solely of opponent stones.
    std::vector<char> has_empty(nreg + 1, 0);
    for (int i = 0; i < N; ++i)
        if (b[i] == EMPTY && rid[i] != 0) has_empty[rid[i]] = 1;
    for (int i = 0; i < N; ++i)
        if (rid[i] != 0 && !has_empty[rid[i]]) rid[i] = 0;
    return nreg;
}

static int label_color(const int8_t* b, int8_t color, std::vector<int>& cid) {
    cid.assign(N, 0);
    std::vector<int> stack;
    stack.reserve(N);
    int nc = 0;
    for (int i = 0; i < N; ++i) {
        if (b[i] != color || cid[i] != 0) continue;
        ++nc;
        cid[i] = nc;
        stack.clear();
        stack.push_back(i);
        while (!stack.empty()) {
            int cur = stack.back();
            stack.pop_back();
            int nb[4];
            int nn = neighbors4(cur, nb);
            for (int t = 0; t < nn; ++t) {
                int q = nb[t];
                if (cid[q] != 0 || b[q] != color) continue;
                cid[q] = nc;
                stack.push_back(q);
            }
        }
    }
    return nc;
}

// Board::calculateAreaForPla (board.cpp:1949-2244).  `result` is shared
// between the black call and the white call; the order matters.
static void area_for_pla(const int8_t* b, const std::vector<int>& pc, int nchain,
                         int8_t pla, bool suicide_legal, int8_t* result) {
    const int8_t opp = (pla == BLACK) ? WHITE : BLACK;
    std::vector<int> rid;
    int nreg = label_regions(b, opp, rid);

    std::vector<std::vector<int>> pts(nreg + 1);
    std::vector<int> esize(nreg + 1, 0);
    for (int i = 0; i < N; ++i) {
        int r = rid[i];
        if (r == 0) continue;
        pts[r].push_back(i);
        if (suicide_legal || b[i] == EMPTY) esize[r]++;
    }

    // Vital pairs.  Deduplicate by (point, chain), then require that every
    // eligible point of the region touches the chain; the denominator is the
    // eligible-point count, not the full region size.
    std::vector<int> vital_count(nchain + 1, 0);
    std::vector<std::vector<int>> vital_chains(nreg + 1);
    std::vector<int> cnt(nchain + 1, 0);
    std::vector<int> touched;
    for (int r = 1; r <= nreg; ++r) {
        if (pts[r].empty() || esize[r] == 0) continue;
        touched.clear();
        for (int p : pts[r]) {
            if (!(suicide_legal || b[p] == EMPTY)) continue;
            int nb[4];
            int nn = neighbors4(p, nb);
            int seen[4];
            int ns = 0;
            for (int t = 0; t < nn; ++t) {
                int c = pc[nb[t]];
                if (c == 0) continue;
                bool dup = false;
                for (int z = 0; z < ns; ++z)
                    if (seen[z] == c) { dup = true; break; }
                if (!dup) seen[ns++] = c;
            }
            for (int z = 0; z < ns; ++z) {
                int c = seen[z];
                if (cnt[c]++ == 0) touched.push_back(c);
            }
        }
        for (int c : touched) {
            if (cnt[c] >= esize[r]) {
                vital_count[c]++;
                vital_chains[r].push_back(c);
            }
            cnt[c] = 0;
        }
    }

    // Benson fixed point.  Only the chains killed in *this* round propagate
    // borders (Python uses `newly[pc]`, not all killed chains).
    std::vector<char> killed(nchain + 1, 0);
    std::vector<char> bordered(nreg + 1, 0);
    while (true) {
        std::vector<int> newly;
        for (int c = 1; c <= nchain; ++c)
            if (!killed[c] && vital_count[c] < 2) newly.push_back(c);
        if (newly.empty()) break;

        std::vector<char> is_new(nchain + 1, 0);
        for (int c : newly) { killed[c] = 1; is_new[c] = 1; }

        std::vector<char> around(N, 0);
        for (int p = 0; p < N; ++p) {
            int c = pc[p];
            if (c == 0 || !is_new[c]) continue;
            int nb[4];
            int nn = neighbors4(p, nb);
            for (int t = 0; t < nn; ++t) around[nb[t]] = 1;
        }

        std::vector<char> just_bordered(nreg + 1, 0);
        bool any = false;
        for (int r = 1; r <= nreg; ++r) {
            if (bordered[r]) continue;
            bool hit = false;
            for (int p : pts[r])
                if (around[p]) { hit = true; break; }
            if (!hit) continue;
            just_bordered[r] = 1;
            bordered[r] = 1;
            any = true;
        }
        if (!any) continue;

        for (int r = 1; r <= nreg; ++r)
            if (just_bordered[r])
                for (int c : vital_chains[r]) vital_count[c]--;
    }

    // Unconditionally alive chains: write their own color.
    for (int p = 0; p < N; ++p) {
        int c = pc[p];
        if (c != 0 && !killed[c]) result[p] = pla;
    }

    // Territory: numInternalSpacesMax2, containsOpp, bordersNonPassAlive.
    std::vector<char> adj_pla(N, 0);
    for (int p = 0; p < N; ++p) {
        if (b[p] != pla) continue;
        adj_pla[p] = 1;
        int nb[4];
        int nn = neighbors4(p, nb);
        for (int t = 0; t < nn; ++t) adj_pla[nb[t]] = 1;
    }
    std::vector<int> num_internal(nreg + 1, 0);
    std::vector<char> contains_opp(nreg + 1, 0);
    for (int r = 1; r <= nreg; ++r) {
        int ni = 0;
        for (int p : pts[r]) {
            if (!adj_pla[p] && ni < 2) ni++;
            if (b[p] == opp) contains_opp[r] = 1;
        }
        num_internal[r] = ni;
    }

    // atLeastOnePla is board-wide, not per region.
    if (nchain > 0) {
        for (int r = 1; r <= nreg; ++r) {
            bool should = ((num_internal[r] <= 1) || !contains_opp[r]) && !bordered[r];
            bool if_empty = !contains_opp[r];
            if (!should && !if_empty) continue;
            for (int p : pts[r]) {
                if (should) result[p] = pla;
                else if (result[p] == EMPTY) result[p] = pla;
            }
        }
    }
}

static void compute_area_ownership(const int8_t* colors, bool suicide_legal, int8_t* own) {
    std::vector<int> bc, wc;
    int nb = label_color(colors, BLACK, bc);
    int nw = label_color(colors, WHITE, wc);
    std::vector<int8_t> result(N, EMPTY);
    area_for_pla(colors, bc, nb, BLACK, suicide_legal, result.data());
    area_for_pla(colors, wc, nw, WHITE, suicide_legal, result.data());
    for (int i = 0; i < N; ++i) {
        if (result[i] == EMPTY && colors[i] != EMPTY) result[i] = colors[i];
        own[i] = (result[i] == BLACK) ? 1 : (result[i] == WHITE ? -1 : 0);
    }
}

// ===========================================================================
// Batch processing
// ===========================================================================
using IntArray = py::array_t<int, py::array::c_style | py::array::forcecast>;

// Run iterLadders on one board and return the ch14 / ch17 planes.
// `opp == 0` disables the ch17 working-move branch (ch15/ch16 only need ch14).
static void compute_ladder_planes(const int8_t* raw, int8_t opp, int ko_loc,
                                  std::vector<char>& lad, std::vector<char>& wrk) {
    LBoard bd;
    bd.init(raw, 19);
    bd.ko_loc = ko_loc;
    lad.assign(N, 0);
    wrk.assign(N, 0);
    std::vector<int> orig_libs(N, 0);
    for (int i = 0; i < N; ++i)
        if (bd.colors[i] != EMPTY) orig_libs[i] = bd.num_liberties(i);
    auto cb = [&](int loc, const std::vector<int>& wm) {
        int cid = bd.chain_of[loc];
        for (int s : bd.chains[cid]) lad[s] = 1;
        if (opp != 0 && bd.colors[loc] == opp && orig_libs[loc] > 1)
            for (int m : wm) wrk[m] = 1;
    };
    iter_ladders(bd, opp, cb);
}

// Debug/parity API: (B,19,19) int8 ownership map in Python's -1/0/+1 convention.
py::array_t<int8_t> area_ownership_map(IntArray boards, int rules_flags) {
    auto ob = boards.unchecked<3>();
    const int B = ob.shape(0);
    py::array_t<int8_t> out({B, 19, 19});
    auto oo = out.mutable_unchecked<3>();
    const bool suicide_legal = (rules_flags & 32) != 0;
    for (int b = 0; b < B; ++b) {
        int8_t raw[N];
        for (int i = 0; i < N; ++i) {
            int v = ob(b, i / 19, i % 19);
            raw[i] = (v > 0) ? BLACK : ((v < 0) ? WHITE : EMPTY);
        }
        int8_t own[N];
        compute_area_ownership(raw, suicide_legal, own);
        for (int i = 0; i < N; ++i) oo(b, i / 19, i % 19) = own[i];
    }
    return out;
}

// Debug/parity API: run one ladder search.
py::tuple ladder_debug(IntArray board, int loc, bool defender_first, int ko_loc) {
    auto ob = board.unchecked<3>();
    int8_t raw[N];
    for (int i = 0; i < N; ++i) {
        int v = ob(0, i / 19, i % 19);
        raw[i] = (v > 0) ? BLACK : ((v < 0) ? WHITE : EMPTY);
    }
    LBoard bd;
    bd.init(raw, 19);
    bd.ko_loc = ko_loc;
    std::vector<int> buf;
    int nc = 0;
    bool r = search_ladder(bd, loc, defender_first, buf, nc);
    return py::make_tuple(r, nc);
}

// Debug/parity API: (ch14, ch17) planes for one board.
py::tuple ladder_planes(IntArray board, int opp, int ko_loc) {
    auto ob = board.unchecked<3>();
    int8_t raw[N];
    for (int i = 0; i < N; ++i) {
        int v = ob(0, i / 19, i % 19);
        raw[i] = (v > 0) ? BLACK : ((v < 0) ? WHITE : EMPTY);
    }
    std::vector<char> lad, wrk;
    compute_ladder_planes(raw, (int8_t)opp, ko_loc, lad, wrk);
    py::array_t<int8_t> la({19, 19}), wa({19, 19});
    auto ola = la.mutable_unchecked<2>();
    auto owa = wa.mutable_unchecked<2>();
    for (int i = 0; i < N; ++i) {
        ola(i / 19, i % 19) = lad[i];
        owa(i / 19, i % 19) = wrk[i];
    }
    return py::make_tuple(la, wa);
}

py::object spatial_spatial(
    IntArray boards,
    IntArray to_play,
    IntArray ko,
    IntArray my_hist,
    IntArray op_hist,
    py::object prev_board,
    py::object prev_prev_board,
    int rules_flags,
    py::object prev_valid,
    py::object prev_prev_valid) {

    auto ob = boards.unchecked<3>();
    const int B = ob.shape(0);

    const int scoring = rules_flags & 0x1;
    const int tax = (rules_flags >> 1) & 0x3;
    if (scoring == 0 && tax != 0) {
        PyErr_SetString(PyExc_NotImplementedError,
                        "calculate_area 暂未实现 TAX_SEKI/TAX_ALL 分支");
        throw py::error_already_set();
    }
    const bool has_area = (scoring == 0);
    const bool suicide_legal = (rules_flags & 32) != 0;

    const bool has_prev = !prev_board.is_none();
    const bool has_prevprev = !prev_prev_board.is_none();
    IntArray prev_arr, prevprev_arr, pv_arr, ppv_arr;
    if (has_prev) prev_arr = prev_board.cast<IntArray>();
    if (has_prevprev) prevprev_arr = prev_prev_board.cast<IntArray>();
    if (!prev_valid.is_none()) pv_arr = prev_valid.cast<IntArray>();
    if (!prev_prev_valid.is_none()) ppv_arr = prev_prev_valid.cast<IntArray>();
    const int* pv_ptr = pv_arr.size() ? pv_arr.data() : nullptr;
    const int* ppv_ptr = ppv_arr.size() ? ppv_arr.data() : nullptr;

    std::vector<py::ssize_t> shape = {(py::ssize_t)B, SPATIAL, 19, 19};
    py::array_t<float> out(shape);
    std::memset(out.mutable_data(), 0, out.nbytes());
    auto ot = out.mutable_unchecked<4>();

    auto otp = to_play.unchecked<1>();
    auto oko = ko.unchecked<1>();
    auto omy = my_hist.unchecked<2>();
    auto oop = op_hist.unchecked<2>();

    for (int b = 0; b < B; ++b) {
        int8_t raw[N], prev_raw[N], pp_raw[N];
        for (int i = 0; i < N; ++i) {
            int v = ob(b, i / 19, i % 19);
            raw[i] = (v > 0) ? BLACK : ((v < 0) ? WHITE : EMPTY);
        }

        // Resolve prev/prev_prev exactly like Python `resolve_ladder_boards`:
        // a missing row falls back to the *resolved* previous board.
        bool p_valid = has_prev;
        if (has_prev) {
            if (pv_ptr) p_valid = pv_ptr[b] != 0;
            if (p_valid) {
                auto o = prev_arr.unchecked<3>();
                for (int i = 0; i < N; ++i) {
                    int v = o(b, i / 19, i % 19);
                    prev_raw[i] = (v > 0) ? BLACK : ((v < 0) ? WHITE : EMPTY);
                }
            }
        }
        if (!p_valid) std::memcpy(prev_raw, raw, N);

        bool pp_valid = has_prevprev;
        if (has_prevprev) {
            if (ppv_ptr) pp_valid = ppv_ptr[b] != 0;
            if (pp_valid) {
                auto o = prevprev_arr.unchecked<3>();
                for (int i = 0; i < N; ++i) {
                    int v = o(b, i / 19, i % 19);
                    pp_raw[i] = (v > 0) ? BLACK : ((v < 0) ? WHITE : EMPTY);
                }
            }
        }
        if (!pp_valid) std::memcpy(pp_raw, prev_raw, N);

        int8_t opp = (otp(b) > 0) ? WHITE : BLACK;      // current-player opponent
        int8_t cur_opp = opp;                            // ch17 condition

        for (int i = 0; i < N; ++i) {
            ot(b, 0, i / 19, i % 19) = 1.0f;
            ot(b, 1, i / 19, i % 19) = (raw[i] == BLACK) ? 1.0f : 0.0f;
            ot(b, 2, i / 19, i % 19) = (raw[i] == WHITE) ? 1.0f : 0.0f;
        }

        int k = (int)oko(b);
        if (k >= 0 && k < N) ot(b, 6, k / 19, k % 19) = 1.0f;

        int locs[5] = {(int)oop(b, 0), (int)omy(b, 0),
                       (int)oop(b, 1), (int)omy(b, 1), (int)oop(b, 2)};
        for (int ch = 0; ch < 5; ++ch)
            if (locs[ch] >= 0 && locs[ch] < N)
                ot(b, 9 + ch, locs[ch] / 19, locs[ch] % 19) = 1.0f;

        // ch3/4/5 (current board chains; no color split)
        LBoard bd;
        bd.init(raw, 19);
        for (int i = 0; i < N; ++i) {
            int libs = bd.num_liberties(i);
            ot(b, 3, i / 19, i % 19) = (libs == 1) ? 1.0f : 0.0f;
            ot(b, 4, i / 19, i % 19) = (libs == 2) ? 1.0f : 0.0f;
            ot(b, 5, i / 19, i % 19) = (libs == 3) ? 1.0f : 0.0f;
        }

        // ch14/15/16/17.  ch15/ch16 are the same ladder search on the previous
        // two boards; the current board's ko is used for all three (official
        // `iterLadders` callers do the same).
        std::vector<char> lad_cur, wrk_cur, lad_prev, lad_pp;
        compute_ladder_planes(raw, cur_opp, k, lad_cur, wrk_cur);
        if (std::memcmp(prev_raw, raw, N) == 0) {
            lad_prev = lad_cur;
        } else {
            std::vector<char> wrk_dummy;
            compute_ladder_planes(prev_raw, 0, k, lad_prev, wrk_dummy);
        }
        if (std::memcmp(pp_raw, prev_raw, N) == 0) {
            lad_pp = lad_prev;
        } else if (std::memcmp(pp_raw, raw, N) == 0) {
            lad_pp = lad_cur;
        } else {
            std::vector<char> wrk_dummy;
            compute_ladder_planes(pp_raw, 0, k, lad_pp, wrk_dummy);
        }

        for (int i = 0; i < N; ++i) {
            ot(b, 14, i / 19, i % 19) = lad_cur[i] ? 1.0f : 0.0f;
            ot(b, 15, i / 19, i % 19) = lad_prev[i] ? 1.0f : 0.0f;
            ot(b, 16, i / 19, i % 19) = lad_pp[i] ? 1.0f : 0.0f;
            ot(b, 17, i / 19, i % 19) = wrk_cur[i] ? 1.0f : 0.0f;
        }

        // ch18/19: Benson area.  TERRITORY is all-zero (no encore in this repo);
        // TAX_SEKI/TAX_ALL raise above.
        if (has_area) {
            int8_t own[N];
            compute_area_ownership(raw, suicide_legal, own);
            int tp = (int)otp(b);
            for (int i = 0; i < N; ++i) {
                int v = (int)own[i] * tp;
                ot(b, 18, i / 19, i % 19) = (v > 0) ? 1.0f : 0.0f;
                ot(b, 19, i / 19, i % 19) = (v < 0) ? 1.0f : 0.0f;
            }
        }
    }

    py::module_ np = py::module_::import("numpy");
    py::object out_obj = py::reinterpret_borrow<py::object>(out.ptr());
    return out_obj.attr("astype")(np.attr("float16"));
}

PYBIND11_MODULE(_feature_v7_cpp, m) {
    m.def("spatial_spatial", &spatial_spatial,
          py::arg("boards"), py::arg("to_play"), py::arg("ko"),
          py::arg("my_hist"), py::arg("op_hist"),
          py::arg("prev_board") = py::none(),
          py::arg("prev_prev_board") = py::none(),
          py::arg("rules_flags") = 0,
          py::arg("prev_valid") = py::none(),
          py::arg("prev_prev_valid") = py::none(),
          "V7 spatial features (C++ implementation)");
    m.def("area_ownership_map", &area_ownership_map,
          py::arg("boards"), py::arg("rules_flags") = 0,
          "V7 Benson ownership map (-1/0/+1, TAX_NONE)");
    m.def("ladder_debug", &ladder_debug,
          py::arg("board"), py::arg("loc"), py::arg("defender_first"),
          py::arg("ko_loc") = -1);
    m.def("ladder_planes", &ladder_planes,
          py::arg("board"), py::arg("opp"), py::arg("ko_loc") = -1);
}
