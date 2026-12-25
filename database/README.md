# Demo database

`wnesny_demo.db` is a SQLite database with the full schema (17 tables, migration `e3a1f5c7d920`), the interests, the
Cairo/Giza zones and demo activity: 13 users, 19 rides, 10 ride requests, 6 messages, 4 reviews and 2 simulated
payments. Every account is made up (`@demo.wnesny.test`). No real user data is in this file.

Accounts such as `mariam@demo.wnesny.test` (passenger), `karim@demo.wnesny.test` (driver) and
`admin@demo.wnesny.test` (admin) all use the password `wnesny-demo-2026`. It is public, for local demos only: never
use this database on a public server.

The ride dates are fixed when the file is built, so its open rides expire. To get new dates, copy the file to
`instance/wnesny_dev.db` and run `flask --app run seed-demo`, which replaces only the demo data.

How it was built (with `DATABASE_URL` pointing to a new file): `flask db upgrade`, `seed-interests`, `load-zones`,
`seed-demo`. The tables are documented in `docs/database-schema.md`.
