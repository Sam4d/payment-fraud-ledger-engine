local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local txn_id = ARGV[2]
local amount_cents = ARGV[3]
local partner_id = ARGV[4]

local w_1m = now_ms - 60000
local w_1h = now_ms - 3600000
local w_24h = now_ms - 86400000
local upper_excl = now_ms - 1

redis.call("ZREMRANGEBYSCORE", key, "-inf", w_24h - 1)
local entries = redis.call("ZRANGEBYSCORE", key, w_24h, upper_excl, "WITHSCORES")

local cnt_1m, sum_1m = 0, 0
local cnt_1h, sum_1h = 0, 0
local cnt_24h, sum_24h = 0, 0
local seen_partners = {}
local uniq_24h = 0

for i = 1, #entries, 2 do
    local member = entries[i]
    local score = tonumber(entries[i + 1])
    local c1 = string.find(member, ":", 1, true)
    local c2 = string.find(member, ":", c1 + 1, true)
    local amt = tonumber(string.sub(member, c1 + 1, c2 - 1))
    local partner = string.sub(member, c2 + 1)

    cnt_24h = cnt_24h + 1
    sum_24h = sum_24h + amt
    if not seen_partners[partner] then
        seen_partners[partner] = true
        uniq_24h = uniq_24h + 1
    end
    if score >= w_1h then
        cnt_1h = cnt_1h + 1
        sum_1h = sum_1h + amt
        if score >= w_1m then
            cnt_1m = cnt_1m + 1
            sum_1m = sum_1m + amt
        end
    end
end

redis.call("ZADD", key, now_ms, txn_id .. ":" .. amount_cents .. ":" .. partner_id)
redis.call("EXPIRE", key, 90000)

return {cnt_1m, sum_1m, cnt_1h, sum_1h, cnt_24h, sum_24h, uniq_24h}
